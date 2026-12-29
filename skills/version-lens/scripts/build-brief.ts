#!/usr/bin/env bun
/**
 * build-brief.ts — Compose MigrationBrief envelope.
 *
 * Reads catalog.jsonl + blast-radius.json + optional requests.md, produces
 * MigrationBrief.json (envelope schema version-lens.brief/v1) and a
 * matching MigrationBrief.md rendering.
 *
 * Usage:
 *   bun build-brief.ts \
 *     --catalog <path> \
 *     --blast-radius <path> \
 *     [--requests-md <path>] \
 *     --task-id TASK-XXX \
 *     --output <path-to-MigrationBrief.json>
 *
 * Exit codes:
 *   0  OK
 *   2  Invalid arguments
 *   3  Catalog or blast-radius missing
 *   6  Unexpected I/O error
 */

import { createHash } from "node:crypto";
import { appendFileSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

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
	before_anchor?: string;
	after_anchor?: string;
	snippet_before?: string;
	snippet_after?: string;
	depends_on?: string[];
	notes?: string;
}

interface BlastRadiusEntry {
	id: string;
	files_matched: number;
	symbols_matched: number;
	matched_files: string[];
	partial_state_detected: boolean;
	is_generated_output?: boolean;
	entry_point_touched?: boolean;
	precondition_satisfied?: boolean;
}

interface BlastRadius {
	schema: string;
	catalog_path: string;
	project_root: string;
	files_scanned: number;
	entries: BlastRadiusEntry[];
}

interface MigrationBriefChange {
	id: string;
	subsystem: string;
	action: string;
	action_subclass?: string;
	severity: string;
	title: string;
	before_anchor?: string;
	after_anchor?: string;
	snippet_before?: string;
	snippet_after?: string;
	blast_radius: {
		files_matched: number;
		symbols_matched: number;
		partial_state_detected: boolean;
		is_generated_output: boolean;
		entry_point_touched: boolean;
	};
	depends_on?: string[];
	notes?: string;
}

interface TaskProposal {
	id: string;
	title: string;
	scope_globs: string[];
	covers_change_ids: string[];
	complexity_class: "STANDALONE" | "MULTI_FILE" | "CROSS_SUBSYSTEM" | "ARCHITECTURAL";
	contains_generated_output: boolean;
	depends_on_task_proposals: string[];
}

interface UrTraceability {
	// v1 emits ADDRESSED only; PARTIAL and SCOPE_OUTSIDE reserved for v2 (operator-assigned in v1).
	ur_id: string;
	status: "ADDRESSED" | "PARTIAL" | "SCOPE_OUTSIDE";
	evidence?: string;
}

interface MigrationBrief {
	schema: "version-lens.brief/v1";
	task_id: string;
	runtime: string;
	from_version: string;
	to_version: string;
	summary: {
		total_changes_in_catalog: number;
		changes_with_hits_in_project: number;
		by_action_class: Record<string, number>;
		by_severity: Record<string, number>;
	};
	changes: MigrationBriefChange[];
	most_likely_to_break_first: string[]; // top change IDs sorted by severity + blast radius
	catalog_rows_with_no_hits: Array<{
		id: string;
		severity: string;
		reason?: string;
	}>;
	task_proposal: TaskProposal[];
	for_human_review: true;
	open_questions: string[];
	ur_traceability: UrTraceability[] | null;
	provenance: Array<{ source: string; content_sha256: string }>;
}

function fail(code: number, msg: string): never {
	process.stderr.write(`build-brief: ${msg}\n`);
	process.exit(code);
}

function parseArgs(argv: string[]): Record<string, string> {
	const out: Record<string, string> = {};
	for (let i = 0; i < argv.length; i++) {
		const a = argv[i];
		if (a.startsWith("--")) out[a.slice(2)] = argv[++i] ?? "";
	}
	return out;
}

function sha256(content: string): string {
	return createHash("sha256").update(content).digest("hex");
}

// Migration-UR regex contract (see SKILL.md §Workflow step 4 and requests.md
// §Migration-UR Regex Contract). Patterns are intentionally broad so that URs
// about *migration analysis* — not just literal "migrate X" — are captured.
// Cyrillic patterns use the RegExp constructor because Bun's literal-regex
// parser sometimes rejects non-ASCII patterns as if they were under Unicode
// flag.
const MIGRATION_UR_PATTERNS: RegExp[] = [
	/\bmigrate\b/i,
	/\bupgrade\b/i,
	/\bupdate runtime\b/i,
	/\bversion delta\b/i,
	/\brelease notes\b/i,
	/\bgeneric\b/i,
	new RegExp("миграц(?:ия|ии|ию)", "i"),
	new RegExp("обновлени(?:е|ю|я)", "i"),
	new RegExp("перевод проекта", "i"),
	new RegExp("разниц", "i"),
	new RegExp("между версиями", "i"),
	new RegExp("линз", "i"),
	new RegExp("релиз ноты", "i"),
];

function scanRequestsMd(path: string): UrTraceability[] | null {
	if (!existsSync(path)) return null;
	const content = readFileSync(path, "utf8");
	// Capture body of each `## UR-NNN` block, stopping at the NEXT `## ` heading
	// (any heading, not just `## UR-`) so trailing meta-sections (e.g.,
	// Migration-UR Regex Contract appendix) do NOT leak into the last UR's body.
	const urBlockRe = /^##\s+(UR-\d+)\s*(?:[^\n]*)\n([\s\S]*?)(?=^##\s|$(?![\s\S]))/gm;
	const out: UrTraceability[] = [];
	let m: RegExpExecArray | null;
	while ((m = urBlockRe.exec(content)) !== null) {
		const id = m[1];
		const body = m[2];
		if (MIGRATION_UR_PATTERNS.some((re) => re.test(body))) {
			out.push({
				ur_id: id,
				status: "ADDRESSED",
				evidence: "matched migration-UR regex set in requests.md",
			});
		}
	}
	return out.length === 0 ? null : out;
}

function classifyComplexity(
	matched_files: number,
	subsystem_count: number,
	action: string,
	entry_point_touched: boolean,
): TaskProposal["complexity_class"] {
	// Entry-point breakage is architectural regardless of file count (one main.zig
	// change re-shapes the whole executable's contract).
	if (entry_point_touched) return "ARCHITECTURAL";
	if (action === "ARCHITECTURE") return "ARCHITECTURAL";
	if (subsystem_count > 1) return "CROSS_SUBSYSTEM";
	if (matched_files <= 1) return "STANDALONE";
	if (matched_files <= 8) return "MULTI_FILE";
	return "CROSS_SUBSYSTEM";
}

// Severity ranking for "most likely to break first" sort.
const SEVERITY_RANK: Record<string, number> = {
	compile_error: 0,
	deprecation_warning: 1,
	behavioural: 2,
	stylistic: 3,
};

// Action ordering for task-proposal sequencing (lower = earlier).
const ACTION_ORDER: Record<string, number> = {
	REPLACE: 1, // including 'rename' subclass — fast wins first
	FIX: 2,
	SIMPLIFY: 3,
	SIGNATURE: 4, // reshape — needs threading the new parameter through
	REWORK: 5,
	ANNOTATE: 6,
	REMOVE: 7,
	ARCHITECTURE: 8, // architectural changes last
};

function effectiveSeverity(c: { severity?: string }): string {
	return c.severity ?? "compile_error";
}

function computeScopeGlobs(
	changeIds: string[],
	blastById: Map<string, BlastRadiusEntry>,
): string[] {
	const files = new Set<string>();
	for (const id of changeIds) {
		const entry = blastById.get(id);
		if (!entry) continue;
		for (const f of entry.matched_files) files.add(f);
	}
	return Array.from(files).sort();
}

function groupIntoTaskProposals(
	changes: MigrationBriefChange[],
	blastById: Map<string, BlastRadiusEntry>,
): TaskProposal[] {
	const bySubsystemAction = new Map<string, MigrationBriefChange[]>();
	for (const c of changes) {
		const key = `${c.subsystem}::${c.action}`;
		const arr = bySubsystemAction.get(key) ?? [];
		arr.push(c);
		bySubsystemAction.set(key, arr);
	}
	const proposals: TaskProposal[] = [];
	let proposalCounter = 0;
	for (const [key, arr] of bySubsystemAction) {
		const [subsystem, action] = key.split("::");
		const totalFiles = arr.reduce((acc, c) => acc + c.blast_radius.files_matched, 0);
		if (totalFiles === 0) continue;
		const subsystem_count = new Set(arr.map((c) => c.subsystem)).size;
		const ids = arr.map((c) => c.id);
		const entryPointTouched = arr.some((c) => c.blast_radius.entry_point_touched);
		const containsGenerated = arr.some((c) => c.blast_radius.is_generated_output);
		proposals.push({
			id: `TP-${String(++proposalCounter).padStart(3, "0")}`,
			title: `${action} ${arr.length} ${subsystem} change(s) [${ids.join(", ")}]`,
			scope_globs: computeScopeGlobs(ids, blastById),
			covers_change_ids: ids,
			complexity_class: classifyComplexity(totalFiles, subsystem_count, action, entryPointTouched),
			contains_generated_output: containsGenerated,
			depends_on_task_proposals: [],
		});
	}

	// Topo-sort proposals: REPLACE → FIX/SIMPLIFY → SIGNATURE/REWORK → ANNOTATE → REMOVE → ARCHITECTURE.
	// Also: proposals containing changes with `depends_on` chain after their dependency.
	proposals.sort((a, b) => {
		// Extract action from the title (it's the first token by construction).
		const actionA = a.title.split(" ")[0];
		const actionB = b.title.split(" ")[0];
		const rankA = ACTION_ORDER[actionA] ?? 99;
		const rankB = ACTION_ORDER[actionB] ?? 99;
		return rankA - rankB;
	});

	// Wire depends_on_task_proposals from change-level depends_on.
	// A proposal P depends on proposal Q if any change in P has `depends_on`
	// listing a change covered by Q.
	const idToProposal = new Map<string, TaskProposal>();
	for (const p of proposals) for (const cid of p.covers_change_ids) idToProposal.set(cid, p);
	for (const p of proposals) {
		const depSet = new Set<string>();
		for (const cid of p.covers_change_ids) {
			const change = changes.find((c) => c.id === cid);
			if (!change?.depends_on) continue;
			for (const upstreamId of change.depends_on) {
				const upstreamProposal = idToProposal.get(upstreamId);
				if (upstreamProposal && upstreamProposal.id !== p.id) depSet.add(upstreamProposal.id);
			}
		}
		p.depends_on_task_proposals = Array.from(depSet).sort();
	}

	return proposals;
}

function renderMarkdown(brief: MigrationBrief): string {
	const out: string[] = [];
	out.push(`# MigrationBrief — ${brief.runtime} ${brief.from_version} -> ${brief.to_version}`);
	out.push("");
	out.push(`> **Task:** ${brief.task_id}`);
	out.push(`> **Schema:** ${brief.schema}`);
	out.push(
		`> **For human review:** ${brief.for_human_review} (this is a first-pass static inventory, NOT a compiler replacement — verify with target toolchain)`,
	);
	out.push("");
	out.push("## Summary");
	out.push("");
	out.push(`- Total changes in catalog: ${brief.summary.total_changes_in_catalog}`);
	out.push(`- Changes with hits in this project: ${brief.summary.changes_with_hits_in_project}`);
	out.push(`- By action class: ${JSON.stringify(brief.summary.by_action_class)}`);
	out.push(`- By severity: ${JSON.stringify(brief.summary.by_severity)}`);
	out.push("");

	// Top-N "first to break" — front-load operator attention.
	if (brief.most_likely_to_break_first.length > 0) {
		out.push("## Most Likely to Break First");
		out.push("");
		out.push(
			"Sorted by severity (`compile_error` → `deprecation_warning` → `behavioural` → `stylistic`), then by blast radius. Address these first.",
		);
		out.push("");
		for (const id of brief.most_likely_to_break_first) {
			const c = brief.changes.find((x) => x.id === id);
			if (!c) continue;
			const sevTag =
				c.severity === "compile_error" ? "🔴" : c.severity === "deprecation_warning" ? "🟡" : "⚪";
			out.push(`- ${sevTag} \`${c.id}\` — ${c.title} (${c.blast_radius.files_matched} files)`);
		}
		out.push("");
	}

	out.push("## Changes (with project hits)");
	out.push("");
	for (const c of brief.changes) {
		out.push(`### ${c.id} — ${c.title}`);
		const subParts = [
			`subsystem: \`${c.subsystem}\``,
			`action: \`${c.action}${c.action_subclass ? `.${c.action_subclass}` : ""}\``,
			`severity: \`${c.severity}\``,
		];
		out.push(`- ${subParts.join(" · ")}`);
		out.push(
			`- blast radius: ${c.blast_radius.files_matched} files / ${c.blast_radius.symbols_matched} symbol hits`,
		);
		if (c.blast_radius.entry_point_touched)
			out.push(`- ⚠ entry-point touched — propagates to whole executable contract`);
		if (c.blast_radius.is_generated_output)
			out.push(
				`- ⚠ matched files are under codegen-output paths — fix the emitter, not the generated files`,
			);
		if (c.blast_radius.partial_state_detected)
			out.push(`- ⚠ partial state detected (both before/after patterns matched somewhere)`);
		if (c.depends_on && c.depends_on.length > 0)
			out.push(`- depends on: ${c.depends_on.map((d) => `\`${d}\``).join(", ")}`);
		if (c.before_anchor) out.push(`- before: ${c.before_anchor}`);
		if (c.after_anchor) out.push(`- after: ${c.after_anchor}`);
		if (c.snippet_before) {
			out.push("");
			out.push("**Before:**");
			out.push("```");
			out.push(c.snippet_before);
			out.push("```");
		}
		if (c.snippet_after) {
			out.push("");
			out.push("**After:**");
			out.push("```");
			out.push(c.snippet_after);
			out.push("```");
		}
		if (c.notes) {
			out.push("");
			out.push(`> ${c.notes}`);
		}
		out.push("");
	}

	out.push("## Proposed Task Decomposition (human-mediated)");
	out.push("");
	out.push(
		"Sorted by recommended execution order: REPLACE (quick wins) → FIX/SIMPLIFY → SIGNATURE/REWORK → ANNOTATE/REMOVE → ARCHITECTURE (last).",
	);
	out.push("");
	for (const p of brief.task_proposal) {
		const flags: string[] = [`[${p.complexity_class}]`];
		if (p.contains_generated_output)
			flags.push("⚠ contains generated output — identify emitter source");
		out.push(`- **${p.id}** ${flags.join(" ")} ${p.title}`);
		if (p.depends_on_task_proposals.length > 0) {
			out.push(`  - depends on: ${p.depends_on_task_proposals.join(", ")}`);
		}
	}
	out.push("");

	// Inverse signal: catalog rows that did NOT fire.
	if (brief.catalog_rows_with_no_hits.length > 0) {
		out.push("## Catalog Rows With No Hits (inverse signal)");
		out.push("");
		out.push(
			"Rows below produced zero hits. This is a *signal*, not a verdict — high-severity rows that did not fire may indicate the catalog matcher is too narrow (catalog gap). Cross-reference with target compiler errors; if the compiler flags a symbol that lives in a no-hit row, file a catalog issue.",
		);
		out.push("");
		const compileErrorNoHits = brief.catalog_rows_with_no_hits.filter(
			(r) => r.severity === "compile_error",
		).length;
		out.push(
			`Total: ${brief.catalog_rows_with_no_hits.length} (of which ${compileErrorNoHits} are \`compile_error\` severity)`,
		);
		out.push("");
	}

	if (brief.ur_traceability !== null) {
		out.push("## UR Traceability");
		out.push("");
		for (const u of brief.ur_traceability) {
			out.push(`- \`${u.ur_id}\` — ${u.status}${u.evidence ? ` (${u.evidence})` : ""}`);
		}
		out.push("");
	}

	out.push("## Provenance");
	out.push("");
	for (const p of brief.provenance) {
		out.push(`- ${p.source} — sha256:${p.content_sha256.slice(0, 12)}…`);
	}
	out.push("");

	out.push("## Next Steps (compiler-as-oracle workflow)");
	out.push("");
	out.push('1. Address rows in "Most Likely to Break First" first.');
	out.push(
		"2. Run the target compiler (`zig build`, `cargo check`, `tsc --noEmit`, etc.) — capture errors as the authoritative break list.",
	);
	out.push(
		"3. Reconcile: brief∩errors = correct catalog rows; brief∖errors = false positives or deferred deprecations; errors∖brief = catalog gaps (file an issue).",
	);
	out.push("4. Fix one cluster, re-build, repeat. The lens is necessary but not sufficient.");
	out.push("");
	return out.join("\n");
}

function renderUrDrafts(brief: MigrationBrief): string {
	const out: string[] = [];
	out.push(`# UR Drafts — ${brief.runtime} ${brief.from_version} -> ${brief.to_version} migration`);
	out.push("");
	out.push(
		`> Generated by build-brief.ts for ${brief.task_id}. Review, edit, and append to your active requests.md.`,
	);
	out.push("");
	let urCounter = 0;
	for (const p of brief.task_proposal) {
		urCounter++;
		out.push(`## UR-${String(urCounter).padStart(3, "0")} — ${p.title.split(" [")[0]}`);
		out.push("");
		out.push(
			`**Statement.** Migrate \`${p.covers_change_ids.join(", ")}\` to the new ${brief.runtime} ${brief.to_version} API.`,
		);
		out.push("");
		out.push(
			`**Scope.** ${p.scope_globs.length > 0 ? p.scope_globs.map((s) => `\`${s}\``).join(", ") : "(none)"}`,
		);
		out.push("");
		out.push(`**Covers catalog rows.** ${p.covers_change_ids.map((id) => `\`${id}\``).join(", ")}`);
		out.push("");
		out.push(`**Complexity class.** \`${p.complexity_class}\``);
		out.push("");
		if (p.depends_on_task_proposals.length > 0) {
			out.push(`**Depends on.** ${p.depends_on_task_proposals.join(", ")}`);
			out.push("");
		}
		if (p.contains_generated_output) {
			out.push(
				`**Warning.** Matched files appear generated. **Migrate the emitter, not the generated output.**`,
			);
			out.push("");
		}
		out.push(
			`**Acceptance.** All catalog rows under "Covers" produce zero hits on a fresh scan; target compiler reports no errors related to migrated symbols; tests pass.`,
		);
		out.push("");
	}
	return out.join("\n");
}

function main(): void {
	const args = parseArgs(process.argv.slice(2));
	const catalogPath = args.catalog;
	const blastPath = args["blast-radius"];
	const requestsPath = args["requests-md"];
	const taskId = args["task-id"];
	const output = args.output;
	if (!catalogPath || !blastPath || !taskId || !output) {
		fail(2, "required args: --catalog --blast-radius --task-id --output");
	}

	let catalogText: string;
	try {
		catalogText = readFileSync(catalogPath, "utf8");
	} catch (err) {
		fail(3, `cannot read catalog: ${catalogPath} (${(err as Error).message})`);
	}
	const rows: CatalogRow[] = catalogText
		.split("\n")
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l) as CatalogRow);
	if (rows.length === 0) fail(3, "catalog is empty");

	let blastText: string;
	try {
		blastText = readFileSync(blastPath, "utf8");
	} catch (err) {
		fail(3, `cannot read blast-radius: ${blastPath} (${(err as Error).message})`);
	}
	const blast: BlastRadius = JSON.parse(blastText);
	const blastById = new Map(blast.entries.map((e) => [e.id, e]));

	const changes: MigrationBriefChange[] = [];
	const byActionClass: Record<string, number> = {};
	const bySeverity: Record<string, number> = {};
	for (const row of rows) {
		const radius = blastById.get(row.id);
		if (!radius || radius.files_matched === 0) continue;
		const severity = row.severity ?? "compile_error";
		changes.push({
			id: row.id,
			subsystem: row.subsystem,
			action: row.action,
			action_subclass: row.action_subclass,
			severity,
			title: row.title,
			before_anchor: row.before_anchor,
			after_anchor: row.after_anchor,
			snippet_before: row.snippet_before,
			snippet_after: row.snippet_after,
			blast_radius: {
				files_matched: radius.files_matched,
				symbols_matched: radius.symbols_matched,
				partial_state_detected: radius.partial_state_detected,
				is_generated_output: radius.is_generated_output ?? false,
				entry_point_touched: radius.entry_point_touched ?? false,
			},
			depends_on: row.depends_on,
			notes: row.notes,
		});
		byActionClass[row.action] = (byActionClass[row.action] ?? 0) + 1;
		bySeverity[severity] = (bySeverity[severity] ?? 0) + 1;
	}

	// "Most likely to break first": sort by severity ASC (compile_error first),
	// then by files_matched DESC. Top 5.
	const mostLikely = [...changes]
		.sort((a, b) => {
			const sa = SEVERITY_RANK[effectiveSeverity(a)] ?? 99;
			const sb = SEVERITY_RANK[effectiveSeverity(b)] ?? 99;
			if (sa !== sb) return sa - sb;
			return b.blast_radius.files_matched - a.blast_radius.files_matched;
		})
		.slice(0, 5)
		.map((c) => c.id);

	// Inverse: catalog rows with no hits. Flag rows with severity compile_error
	// that didn't fire — these are catalog-gap candidates if the operator's
	// compiler later reports errors in this area.
	const catalogRowsWithNoHits = rows
		.filter((row) => {
			const radius = blastById.get(row.id);
			return !radius || radius.files_matched === 0;
		})
		.map((row) => ({
			id: row.id,
			severity: row.severity ?? "compile_error",
			reason:
				blastById.get(row.id)?.precondition_satisfied === false
					? "precondition not satisfied"
					: undefined,
		}));

	const taskProposal = groupIntoTaskProposals(changes, blastById);

	if (!requestsPath) {
		process.stderr.write(
			"build-brief: --requests-md not provided; ur_traceability will be null. Pass --requests-md <path> to capture migration URs.\n",
		);
	}
	const urs = requestsPath ? scanRequestsMd(requestsPath) : null;

	const brief: MigrationBrief = {
		schema: "version-lens.brief/v1",
		task_id: taskId,
		runtime: rows[0].runtime,
		from_version: rows[0].from_version,
		to_version: rows[0].to_version,
		summary: {
			total_changes_in_catalog: rows.length,
			changes_with_hits_in_project: changes.length,
			by_action_class: byActionClass,
			by_severity: bySeverity,
		},
		changes,
		most_likely_to_break_first: mostLikely,
		catalog_rows_with_no_hits: catalogRowsWithNoHits,
		task_proposal: taskProposal,
		for_human_review: true,
		open_questions: [],
		ur_traceability: urs,
		provenance: [
			{ source: resolve(catalogPath), content_sha256: sha256(catalogText) },
			{ source: resolve(blastPath), content_sha256: sha256(blastText) },
		],
	};

	const startedAt = new Date().toISOString();
	try {
		writeFileSync(output, JSON.stringify(brief, null, 2) + "\n", "utf8");
		const mdPath = output.replace(/\.json$/, ".md");
		writeFileSync(mdPath, renderMarkdown(brief), "utf8");
		const urDraftsPath = args["emit-ur-drafts"];
		if (urDraftsPath) {
			writeFileSync(urDraftsPath, renderUrDrafts(brief), "utf8");
			process.stderr.write(`build-brief: UR drafts written to ${urDraftsPath}\n`);
		}
	} catch (err) {
		fail(6, `cannot write output: ${(err as Error).message}`);
	}

	const evidencePath = join(dirname(resolve(output)), "MigrationBrief.evidence.jsonl");
	const evidenceRow = {
		step: "build-brief",
		started_at: startedAt,
		finished_at: new Date().toISOString(),
		inputs: {
			catalog: resolve(catalogPath),
			blast_radius: resolve(blastPath),
			requests_md: requestsPath ? resolve(requestsPath) : null,
			task_id: taskId,
		},
		outputs: {
			brief_json: resolve(output),
			changes_count: changes.length,
			task_proposals: taskProposal.length,
			ur_count: urs?.length ?? null,
		},
		exit_status: 0,
	};
	try {
		appendFileSync(evidencePath, JSON.stringify(evidenceRow) + "\n", "utf8");
	} catch {
		// evidence trail is best-effort
	}

	process.stdout.write(
		`build-brief: wrote ${output} (${changes.length} active changes, ${taskProposal.length} task proposals).\n`,
	);
}

main();
