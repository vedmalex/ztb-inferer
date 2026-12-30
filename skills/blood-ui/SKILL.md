---
name: blood-ui
description: "Разработка интерфейсов на Blood 0.0.28 с anomalyco/blood pkg/ui: MVU, desktop, web/Wasm и iOS."
---

# UI на Blood (`pkg/ui`)

Ориентируйся на `blood guide ui` версии 0.0.28 и API установленного toolchain. Не выводи публичный API из внутренних деталей реализации.

## Структура приложения
- Используй MVU: состояние `S`, сообщения `Msg`, чистый повторяемый `draw(S, mut ui.View<Msg>)` и для ui.app.run обработчик `on(mut S, move Msg, mut ui.Cmds<Msg>)`.
- Обновляй состояние только в `on`; `draw` описывает дерево и привязки событий, не выполняет I/O и не мутирует состояние.
- Desktop: `ui.app.run` для одного окна или `ui.app.Runner` для нескольких. Web/iOS: `ui.App<Msg>` с `ui.web.Surface<Msg>` / `ui.ios.Surface<Msg>` и `ui.dispatch`; после внешних обновлений вызови `w.invalidate()`.
- Зависимости `ui` и `ui.app` подключай как Blood-пакеты с требуемыми FFI-разрешениями по `blood guide ui`; не заменяй их Bloodshot API или сторонним UI-фреймворком.

## Дерево и layout
- Строй UI через scoped builders: `v.col`, `v.row`, `v.stack`, `v.scroll`, `v.grid`, `v.list` и trailing closure. `open_*`/`end` оставляй внутри примитивов с немедленным `defer`.
- `ui.Box` задаёт геометрию: `w`, `h`, `gap`, `align`, `justify`, `pad`; по умолчанию ширина `.Fill`, высота `.Hug`. Сначала выбирай constraints/layout, затем стиль.
- Повторяемым и перемещаемым элементам назначай стабильные семантические ключи (`ui.key("course").child(id)` или ключ контейнера). Не полагайся на позицию в списке как идентичность при вставке/удалении; используй индексные builders только для действительно позиционных детей.
- Для часто повторяемых стилей вычисляй `v.style(...)` вне цикла. Не сохраняй `StyleId` между кадрами; используй `Scene.intern_style` вне `draw`, если нужен стабильный interned style.
- Для длинного контента используй scroll/list и ограничивай вложенность; проверяй `.Fill`/`.Hug` на целевых размерах окна.

## События, focus и доступность
- Связывай ввод с сообщениями через `v.on_click`, `v.key`, `ui.kit` и keyed-поля (`field`, `text_field`, `editor`); обработчик должен менять модель, а не напрямую править дерево.
- Используй нативные контролы и метки: у поля всегда есть понятный label, переключатели и кнопки доступны клавиатуре, порядок фокуса соответствует чтению.
- Явно проверяй видимый keyboard focus и контраст состояний hover/pressed/disabled. Учитывай `ui.Cmds.focus` и объявленную accessibility-семантику.
- Не редактируй `Window.core.fb` и `sh.a11y_*` напрямую: declared frame передаёт hit targets и `A11yNode`.

## Motion и платформы
- Уважай `w.prefer(.Full | .Reduced | .Instant)`: при reduced/instant убирай необязательное движение; анимация не должна быть единственным каналом обратной связи.
- Для переходов используй `Style.transition`, `Style.animate`, `fade_enter/exit`, `spring` и команды `ui.Cmds.animate` по назначению; не пересоздавай таймеры и состояние случайно в `draw`.
- Desktop, web/Wasm и iOS используют общий `ui.App<Msg>`/модель; адаптируй размеры, клавиатуру, pointer/touch и системный focus к каждой поверхности.
- Web/iOS callbacks следуют ограничениям пакета `ui`; используй только объявленные поверхности и callbacks из руководства.

## Проверка
- Сверяй сигнатуры и актуальные примеры: `blood guide ui`, `blood map --deps --outline 'pkg/ui/**'`, локальные `pkg/ui/README.md`.
- Проверяй redraw, пустое/длинное состояние, смену размера, клавиатурную навигацию, reduced motion и каждый целевой surface.
- Для автоматизированных сценариев и headless UI проверок следуй [blood-ui-testing](../blood-ui-testing/SKILL.md); для синтаксиса и владения — [blood](../blood/SKILL.md).

## Источники и зависимости
- [Руководство UI](https://github.com/anomalyco/blood/blob/v0.0.28/docs/guide/ui.md) и [примеры pkg/ui](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/ui/README.md). Для Android отдельно проверь требования [ui.android](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/ui/android) и работу ввода на устройстве.
- Для `ui` в Blood 0.0.28 проверь запись `Dep { name: "ui", source: .Blood, allow_ffi: true, allow_callbacks: ["blood_ui_live_relayout_cb"] }`. Для desktop runner добавляется `Dep { name: "ui.app", source: .Blood, allow_ffi: true }`. После согласованного изменения зависимостей обнови lock через `blood pkg lock`.
