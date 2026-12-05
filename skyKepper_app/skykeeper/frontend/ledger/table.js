const columns = [
    {key: "file", label: "Archivo"},
    {key: "class", label: "Clase"},
    {key: "score", label: "Puntuación"},
    {key: "status", label: "Estado"},
];
const number = new Intl.NumberFormat("es-CL", {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const percent = score => `${number.format(score * 100)} %`;
const collator = new Intl.Collator("es-CL", {sensitivity: "base", numeric: true});

function element(tag, text, attributes = {}) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
}

function statistics(key, rows) {
    if (key !== "score") {
        const counts = new Map();
        for (const row of rows) {
            const label = row[key];
            if (label !== "—") counts.set(label, (counts.get(label) || 0) + 1);
        }
        return [...counts.entries()].sort(([a], [b]) => collator.compare(a, b));
    }
    const values = rows.map(row => row.score).filter(score => score !== null).sort((a, b) => a - b);
    const count = values.length;
    if (!count) return [];
    const middle = Math.floor(count / 2);
    const median = count % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
    return [
        ["Con puntuación", count],
        ["Promedio", percent(values.reduce((sum, score) => sum + score, 0) / count)],
        ["Mediana", percent(median)],
        ["Mínima", percent(values[0])],
        ["Máxima", percent(values[count - 1])],
    ];
}

export default function ({parentElement, data, setStateValue}) {
    const root = parentElement.querySelector(".ledger");
    const header = root.querySelector("thead tr");
    const body = root.querySelector("tbody");
    const output = root.querySelector("output");
    const {rows, state} = data;
    const filters = {...state.filters};
    let sort = state.sort;
    let selected = state.selected;

    function visibleRows() {
        const matching = rows.filter(row => {
            const position = row.score === null ? null : Math.round(row.score * 10000) / 100;
            if (filters.file && !row.file.toLocaleLowerCase("es-CL").includes(filters.file)) return false;
            if (filters.class && row.class !== filters.class) return false;
            if (filters.status && row.status !== filters.status) return false;
            return !filters.score || (position !== null && position >= filters.score[0] && position <= filters.score[1]);
        });
        if (!sort) return matching;
        const {key, direction} = sort;
        return matching.sort((a, b) => {
            if (key !== "score") return direction * collator.compare(a[key], b[key]);
            if (a.score === null) return Number(b.score !== null);
            if (b.score === null) return -1;
            return direction * (a.score - b.score);
        });
    }

    function draw() {
        const matching = visibleRows();
        if (!matching.some(row => row.index === selected)) {
            selected = (matching.find(row => row.score !== null) || matching[0])?.index ?? null;
        }
        output.textContent = `Mostrando ${matching.length} de ${rows.length} alertas del último lote.`;
        body.replaceChildren();
        for (const row of matching) {
            const tr = element("tr", null, {"data-index": row.index});
            const choose = element("button", row.file, {
                type: "button", class: "row-button",
                "aria-label": `Inspeccionar alerta ${row.index + 1}: ${row.file}`,
                "aria-pressed": String(row.index === selected),
            });
            if (row.index === selected) tr.classList.add("selected");
            const pick = () => {
                selected = row.index;
                commit();
            };
            tr.addEventListener("click", pick);
            const first = element("td");
            first.append(choose);
            tr.append(first, element("td", row.class),
                element("td", row.score === null ? "—" : percent(row.score)),
                element("td", row.status));
            body.append(tr);
        }
        if (!matching.length) {
            const tr = element("tr");
            tr.append(element("td", "No hay alertas que coincidan con los filtros.", {colspan: 4}));
            body.append(tr);
        }
    }

    function commit() {
        draw();
        setStateValue("table_state", {filters, sort, selected});
    }

    header.replaceChildren();
    for (const {key, label} of columns) {
        const th = element("th", null, {scope: "col"});
        if (sort?.key === key) th.setAttribute("aria-sort", sort.direction === 1 ? "ascending" : "descending");
        const menu = element("div", null, {id: `menu-${key}`, popover: "auto"});
        const button = element("button", `${label} ⌄`, {
            type: "button", class: "column-button", popovertarget: menu.id,
            "aria-label": `Opciones de ${label}`, "aria-pressed": String(Boolean(filters[key])),
        });
        const actions = element("div", null, {class: "menu-actions"});
        const sortButtons = key === "score" ? ["Menor a mayor", "Mayor a menor"] : ["Ordenar de A a Z", "Ordenar de Z a A"];
        for (const [i, text] of sortButtons.entries()) {
            const direction = i ? -1 : 1;
            const active = sort?.key === key && sort.direction === direction;
            const sortButton = element("button", text, {type: "button", "aria-pressed": String(active)});
            sortButton.addEventListener("click", () => {
                sort = active ? null : {key, direction};
                menu.hidePopover();
                commit();
            });
            actions.append(sortButton);
        }
        menu.append(actions);

        const form = element("form");
        const addField = (title, node) => {
            const field = element("label", title);
            field.append(node);
            form.append(field);
            return node;
        };
        let filterValue;
        if (key === "score") {
            const minimum = addField("Puntuación mínima (%)", element("input", null, {type:"number", min:0, max:100, step:0.01}));
            const maximum = addField("Puntuación máxima (%)", element("input", null, {type:"number", min:0, max:100, step:0.01}));
            [minimum.value, maximum.value] = filters.score || [0, 100];
            minimum.oninput = maximum.oninput = () => maximum.setCustomValidity("");
            filterValue = () => {
                const low = minimum.value === "" ? 0 : Number(minimum.value);
                const high = maximum.value === "" ? 100 : Number(maximum.value);
                if (low > high) {
                    maximum.setCustomValidity("La puntuación máxima debe ser mayor o igual a la mínima.");
                    maximum.reportValidity();
                    return undefined;
                }
                return low === 0 && high === 100 ? null : [low, high];
            };
        } else if (key === "file") {
            const search = addField("Buscar archivo", element("input", null, {type:"search", placeholder:"Escribe parte del nombre"}));
            search.value = filters.file || "";
            filterValue = () => search.value.trim().toLocaleLowerCase("es-CL");
        } else {
            const select = element("select");
            select.append(element("option", "Todos", {value: ""}));
            const options = [...new Set(rows.map(row => row[key]))].sort(collator.compare);
            for (const option of options) {
                select.append(element("option", option === "—" ? "Sin clase asignada" : option, {value: option}));
            }
            select.value = filters[key] || "";
            addField(`Filtrar por ${label.toLocaleLowerCase("es-CL")}`, select);
            filterValue = () => select.value;
        }
        const filterActions = element("div", null, {class: "menu-actions"});
        const reset = element("button", "Limpiar filtro", {type: "button"});
        reset.addEventListener("click", () => {
            delete filters[key];
            menu.hidePopover();
            commit();
        });
        filterActions.append(element("button","Aplicar filtro",{type:"submit"}), reset);
        form.append(filterActions);
        form.addEventListener("submit", event => {
            event.preventDefault();
            const value = filterValue();
            if (value === undefined) return;
            if (value) filters[key] = value;
            else delete filters[key];
            menu.hidePopover();
            commit();
        });
        menu.append(form);

        const placeMenu = () => {
            if (!menu.matches(":popover-open")) return;
            const bounds = button.getBoundingClientRect();
            const box = menu.getBoundingClientRect();
            menu.style.left = `${Math.max(10, Math.min(bounds.left, window.innerWidth - box.width - 10))}px`;
            menu.style.top = `${Math.max(10, Math.min(bounds.bottom + 4, window.innerHeight - box.height - 10))}px`;
        };
        if (key !== "file") {
            const stats = element("details");
            stats.addEventListener("toggle", placeMenu);
            stats.append(element("summary", "Estadísticas"));
            const rowsWithStats = statistics(key, visibleRows());
            if (rowsWithStats.length) {
                const list = element("dl");
                for (const [stat, value] of rowsWithStats) list.append(element("dt", stat), element("dd", value));
                stats.append(list);
            } else {
                stats.append(element("p", "Sin datos en las alertas visibles."));
            }
            menu.append(stats);
        }
        menu.addEventListener("toggle", placeMenu);
        th.append(button, menu);
        header.append(th);
    }
    draw();
}
