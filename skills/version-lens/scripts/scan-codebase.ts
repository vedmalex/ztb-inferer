#!/usr/bin/env bun
/**
 * scan-codebase.ts — version-lens blast-radius scanner.
 *
 * Walks a project root, applies each catalog row's matchers, and emits a
 * blast-radius.json with per-row hit counts.
 *
 * Usage:
 *   bun scan-codebase.ts \
 *     --catalog <path-to-catalog.jsonl> \
 *     --project-root <path> \
 *     [--scope-globs '["**\/*.zig"]'] \
 *     [--exclude-globs '["zig-cache/**"]'] \
 *     --output <path-to-blast-radius.json>
 *
 * Exit codes:
 *   0  OK
 *   2  Invalid arguments
 *   3  Catalog missing/unreadable
 *   4  All files excluded
 *   5  Invalid matcher regex
 *   6  Unexpected I/O error
 */

import { appendFileSync, readFileSync, writeFileSync, statSync, readdirSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";

interface MatcherContext {
	exclude_comment_lines?: boolean;
	exclude_string_literals?: boolean;
}
interface Matcher {
	kind: "regex";
	pattern: string;
	context?: MatcherContext;
}
interface CatalogRow {
	id: string;
	runtime: string;
	from_version: string;
	to_version: string;
	subsystem: string;
	action: string;
	action_subclass?: string;
	severity?: string;
	title: string;
	matchers: Matcher[];
	after_matchers?: Matcher[];
	negative_matchers?: Matcher[];
	precondition?: { any_match: string[] };
	depends_on?: string[];
	notes?: string;
}

// Per-runtime defaults: scope, exclude, codegen output paths, entry-point
// patterns. ADDED to user-supplied --scope-globs and --exclude-globs (not
// replaced). Runtime is read from the first catalog row.
const RUNTIME_DEFAULTS: Record<
	string,
	{
		scope: string[];
		exclude: string[];
		codegen_output: string[];
		entry_point_globs: string[];
	}
> = {
	zig: {
		scope: ["**/*.zig", "build.zig.zon"],
		exclude: ["zig-cache/**", ".zig-cache/**", "zig-out/**", "**/translate_c_output/**"],
		codegen_output: ["*-out/**", "**/gen/**", "**/generated/**"],
		entry_point_globs: ["**/main.zig", "src/main.zig"],
	},
};

// Hard-skip directories at walk time — never readable code, would just burn I/O.
const HARD_SKIP_DIRS = new Set([
	".git",
	"node_modules",
	"zig-cache",
	".zig-cache",
	"zig-out",
	"dist",
	"build",
	".next",
	".nuxt",
	".cache",
]);
interface BlastRadiusEntry {
	id: string;
	files_matched: number;
	symbols_matched: number;
	matched_files: string[];
	partial_state_detected: boolean;
	is_generated_output: boolean; // any matched file lives under codegen_output globs
	entry_point_touched: boolean; // any matched file lives under entry_point_globs
	precondition_satisfied: boolean; // true if no precondition OR precondition fired
}
interface BlastRadius {
	schema: "version-lens.blast-radius/v1";
	scanned_at: string;
	project_root: string;
	catalog_path: string;
	scope_globs: string[];
	exclude_globs: string[];
	files_scanned: number;
	entries: BlastRadiusEntry[];
}

// -------- arg parsing -------------------------------------------------------

function parseArgs(argv: string[]): Record<string, string> {
	const out: Record<string, string> = {};
	for (let i = 0; i < argv.length; i++) {
		const a = argv[i];
		if (a.startsWith("--")) {
			const key = a.slice(2);
			out[key] = argv[++i] ?? "";
		}
	}
	return out;
}

function parseJsonArray(value: string | undefined, fallback: string[]): string[] {
	if (!value) return fallback;
	try {
		const parsed = JSON.parse(value);
		if (!Array.isArray(parsed)) throw new Error("not an array");
		return parsed.map(String);
	} catch (err) {
		fail(2, `invalid --json-array argument: ${value} (${(err as Error).message})`);
	}
}

function fail(code: number, msg: string): never {
	process.stderr.write(`scan-codebase: ${msg}\n`);
	process.exit(code);
}

// -------- glob matcher (minimal) --------------------------------------------

function globToRegex(glob: string): RegExp {
	const escaped = glob
		.replace(/[.+^$()|[\]{}]/g, "\\$&")
		.replace(/\*\*\//g, "@@DOUBLESTAR_SLASH@@")
		.replace(/\*\*/g, "@@DOUBLESTAR@@")
		.replace(/\*/g, "[^/]*")
		.replace(/\?/g, "[^/]")
		.replace(/@@DOUBLESTAR_SLASH@@/g, "(?:.*/)?")
		.replace(/@@DOUBLESTAR@@/g, ".*");
	return new RegExp(`^${escaped}$`);
}

function matchesAnyGlob(relPath: string, globs: string[]): boolean {
	if (globs.length === 0) return false;
	return globs.some((g) => globToRegex(g).test(relPath));
}

// -------- file walker -------------------------------------------------------

function* walk(dir: string, root: string): Generator<string> {
	let entries: string[];
	try {
		entries = readdirSync(dir);
	} catch {
		return;
	}
	for (const name of entries) {
		if (HARD_SKIP_DIRS.has(name)) continue;
		const full = join(dir, name);
		let stat: ReturnType<typeof statSync>;
		try {
			stat = statSync(full);
		} catch {
			continue;
		}
		if (stat.isDirectory()) {
			yield* walk(full, root);
		} else if (stat.isFile()) {
			yield relative(root, full);
		}
	}
}

// -------- context filters ---------------------------------------------------

const FULL_LINE_COMMENT_RE = /^\s*\/\//;
const INLINE_COMMENT_RE = /\s*\/\/.*$/;

// v1 assumes // line comments (C/C++/Zig/Rust/TS/JS family).
// Future runtimes using # (Python/Ruby) or -- (SQL/Haskell) need a per-runtime
// `comment_prefix` parameter — backlog (see README §Hidden Zig-isms).
function stripContext(line: string, ctx: MatcherContext | undefined): string | null {
	if (!ctx) return line;
	let work = line;
	if (ctx.exclude_comment_lines) {
		if (FULL_LINE_COMMENT_RE.test(work)) return null;
		work = work.replace(INLINE_COMMENT_RE, "");
	}
	if (ctx.exclude_string_literals) {
		work = work.replace(/"(?:[^"\\]|\\.)*"/g, '""');
	}
	return work;
}

interface CompiledMatcher {
	ctx: MatcherContext | undefined;
	re: RegExp; // already compiled with the `g` flag for per-line .match() calls
}

function compileMatcher(m: Matcher, rowId: string): CompiledMatcher {
	try {
		return { ctx: m.context, re: new RegExp(m.pattern, "g") };
	} catch (err) {
		fail(5, `invalid regex in row ${rowId}: ${m.pattern} (${(err as Error).message})`);
	}
}

function countMatches(
	fileContent: string,
	compiled: CompiledMatcher[],
	compiledNegatives: CompiledMatcher[],
): { fileHit: boolean; symbolHits: number } {
	let symbolHits = 0;
	let fileHit = false;
	const lines = fileContent.split("\n");
	for (const line of lines) {
		for (const { ctx, re } of compiled) {
			const filtered = stripContext(line, ctx);
			if (filtered === null) continue;
			re.lastIndex = 0;
			const m = filtered.match(re);
			if (!m || m.length === 0) continue;
			// If any negative_matcher fires on the same line, suppress this hit.
			let suppressed = false;
			for (const neg of compiledNegatives) {
				const negFiltered = stripContext(line, neg.ctx);
				if (negFiltered === null) continue;
				neg.re.lastIndex = 0;
				if (neg.re.test(negFiltered)) {
					suppressed = true;
					break;
				}
			}
			if (suppressed) continue;
			fileHit = true;
			symbolHits += m.length;
		}
	}
	return { fileHit, symbolHits };
}

// -------- main --------------------------------------------------------------

function main(): void {
	const args = parseArgs(process.argv.slice(2));
	const catalog = args.catalog;
	const projectRoot = args["project-root"];
	const output = args.output;
	if (!catalog || !projectRoot || !output) {
		fail(2, "required args: --catalog --project-root --output");
	}

	const userScopeGlobs = parseJsonArray(args["scope-globs"], []);
	const userExcludeGlobs = parseJsonArray(args["exclude-globs"], []);

	let catalogText: string;
	try {
		catalogText = readFileSync(catalog, "utf8");
	} catch (err) {
		fail(3, `cannot read catalog: ${catalog} (${(err as Error).message})`);
	}

	const rows: CatalogRow[] = catalogText
		.split("\n")
		.filter((l) => l.trim())
		.map((l, i) => {
			try {
				return JSON.parse(l) as CatalogRow;
			} catch (err) {
				fail(3, `catalog row ${i + 1} is not valid JSON: ${(err as Error).message}`);
			}
		});

	// Merge per-runtime defaults with user-supplied globs (additive).
	const runtime = rows[0]?.runtime ?? "";
	const defaults = RUNTIME_DEFAULTS[runtime] ?? {
		scope: [],
		exclude: [],
		codegen_output: [],
		entry_point_globs: [],
	};

	// Read .versionlensignore from project root (optional, additive exclude).
	const absRoot = resolve(projectRoot);
	let dotIgnoreGlobs: string[] = [];
	const ignorePath = join(absRoot, ".versionlensignore");
	try {
		if (statSync(ignorePath).isFile()) {
			dotIgnoreGlobs = readFileSync(ignorePath, "utf8")
				.split("\n")
				.map((l) => l.trim())
				.filter((l) => l && !l.startsWith("#"));
		}
	} catch {
		// file missing is fine
	}

	const scopeGlobs = Array.from(new Set([...defaults.scope, ...userScopeGlobs]));
	const excludeGlobs = Array.from(
		new Set([...defaults.exclude, ...dotIgnoreGlobs, ...userExcludeGlobs]),
	);

	try {
		if (!statSync(absRoot).isDirectory()) fail(2, `project-root not a directory: ${absRoot}`);
	} catch (err) {
		fail(2, `project-root unreadable: ${absRoot} (${(err as Error).message})`);
	}

	process.stderr.write(
		`scan-codebase: runtime=${runtime} scope_globs=${JSON.stringify(scopeGlobs)} exclude_globs=${JSON.stringify(excludeGlobs)}` +
			(dotIgnoreGlobs.length > 0
				? ` (.versionlensignore added ${dotIgnoreGlobs.length} pattern(s))`
				: "") +
			"\n",
	);

	const allFiles: string[] = [];
	for (const f of walk(absRoot, absRoot)) {
		if (excludeGlobs.length > 0 && matchesAnyGlob(f, excludeGlobs)) continue;
		if (scopeGlobs.length > 0 && !matchesAnyGlob(f, scopeGlobs)) continue;
		allFiles.push(f);
	}

	if (allFiles.length === 0) {
		fail(4, "no files matched scope/exclude filters");
	}

	process.stderr.write(
		`scan-codebase: ${allFiles.length} files in scope; ${rows.length} catalog rows to apply.\n`,
	);

	// Pre-compile all matchers ONCE so per-line work is just regex execution.
	const compiledRows = rows.map((row) => ({
		row,
		matchers: row.matchers.map((m) => compileMatcher(m, row.id)),
		afterMatchers: (row.after_matchers ?? []).map((m) => compileMatcher(m, row.id)),
		negativeMatchers: (row.negative_matchers ?? []).map((m) => compileMatcher(m, row.id)),
		preconditionRegexes: (row.precondition?.any_match ?? []).map((p) => {
			try {
				return new RegExp(p);
			} catch (err) {
				fail(5, `invalid precondition regex in row ${row.id}: ${p} (${(err as Error).message})`);
			}
		}),
	}));

	// Pre-pass: which rows have their precondition satisfied?
	// Only applies if a row defines precondition.any_match — rows without
	// preconditions are always satisfied.
	const preconditionSatisfied: boolean[] = compiledRows.map(
		(cr) => cr.preconditionRegexes.length === 0,
	);
	for (let ri = 0; ri < compiledRows.length; ri++) {
		if (preconditionSatisfied[ri]) continue;
		const regs = compiledRows[ri].preconditionRegexes;
		for (const rel of allFiles) {
			let content: string;
			try {
				content = readFileSync(join(absRoot, rel), "utf8");
			} catch {
				continue;
			}
			if (regs.some((re) => re.test(content))) {
				preconditionSatisfied[ri] = true;
				break;
			}
		}
	}

	const entries: BlastRadiusEntry[] = compiledRows.map(() => ({
		id: "",
		files_matched: 0,
		symbols_matched: 0,
		matched_files: [],
		partial_state_detected: false,
		is_generated_output: false,
		entry_point_touched: false,
		precondition_satisfied: true,
	}));
	const matchedBuffers: string[][] = compiledRows.map(() => []);
	const afterMatchedBuffers: Set<string>[] = compiledRows.map(() => new Set<string>());

	const PROGRESS_EVERY = 200;
	for (let fi = 0; fi < allFiles.length; fi++) {
		const rel = allFiles[fi];
		let content: string;
		try {
			content = readFileSync(join(absRoot, rel), "utf8");
		} catch {
			continue;
		}
		for (let ri = 0; ri < compiledRows.length; ri++) {
			if (!preconditionSatisfied[ri]) continue; // row gated out by precondition
			const cr = compiledRows[ri];
			const before = countMatches(content, cr.matchers, cr.negativeMatchers);
			if (before.fileHit) {
				matchedBuffers[ri].push(rel);
				entries[ri].symbols_matched += before.symbolHits;
			}
			if (cr.afterMatchers.length > 0) {
				const after = countMatches(content, cr.afterMatchers, []);
				if (after.fileHit) afterMatchedBuffers[ri].add(rel);
			}
		}
		if ((fi + 1) % PROGRESS_EVERY === 0) {
			const rowsWithHits = matchedBuffers.filter((b) => b.length > 0).length;
			process.stderr.write(
				`scan-codebase: ${fi + 1}/${allFiles.length} files scanned (${rowsWithHits}/${rows.length} catalog rows hit so far)\n`,
			);
		}
	}

	for (let ri = 0; ri < compiledRows.length; ri++) {
		const matched = matchedBuffers[ri].sort();
		entries[ri].id = compiledRows[ri].row.id;
		entries[ri].matched_files = matched;
		entries[ri].files_matched = matched.length;
		entries[ri].partial_state_detected = matched.some((f) => afterMatchedBuffers[ri].has(f));
		entries[ri].is_generated_output =
			defaults.codegen_output.length > 0 &&
			matched.some((f) => matchesAnyGlob(f, defaults.codegen_output));
		entries[ri].entry_point_touched =
			defaults.entry_point_globs.length > 0 &&
			matched.some((f) => matchesAnyGlob(f, defaults.entry_point_globs));
		entries[ri].precondition_satisfied = preconditionSatisfied[ri];
	}

	const result: BlastRadius = {
		schema: "version-lens.blast-radius/v1",
		scanned_at: new Date().toISOString(),
		project_root: absRoot,
		catalog_path: resolve(catalog),
		scope_globs: scopeGlobs,
		exclude_globs: excludeGlobs,
		files_scanned: allFiles.length,
		entries,
	};

	try {
		writeFileSync(output, JSON.stringify(result, null, 2) + "\n", "utf8");
	} catch (err) {
		fail(6, `cannot write output: ${output} (${(err as Error).message})`);
	}

	// Evidence file lives next to --output so scan + build share the same audit
	// trail when invoked back-to-back with a common output dir.
	const evidencePath = join(dirname(resolve(output)), "MigrationBrief.evidence.jsonl");
	const evidenceRow = {
		step: "scan-codebase",
		started_at: result.scanned_at,
		finished_at: new Date().toISOString(),
		inputs: {
			catalog: resolve(catalog),
			project_root: absRoot,
			scope_globs: scopeGlobs,
			exclude_globs: excludeGlobs,
		},
		outputs: {
			blast_radius_path: resolve(output),
			files_scanned: allFiles.length,
			rows_with_hits: entries.filter((e) => e.files_matched > 0).length,
		},
		exit_status: 0,
	};
	try {
		appendFileSync(evidencePath, JSON.stringify(evidenceRow) + "\n", "utf8");
	} catch {
		// evidence trail is best-effort; do not fail the scan if the file is unwritable
	}

	process.stdout.write(
		`scan-codebase: scanned ${allFiles.length} files; ${entries.filter((e) => e.files_matched > 0).length} of ${entries.length} catalog rows have hits.\n`,
	);
}

main();
