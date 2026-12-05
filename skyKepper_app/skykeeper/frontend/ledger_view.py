# Tabla de resultados con opciones de columna en español.

from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).with_name("ledger")
render_ledger = st.components.v2.component(
    "skykeeper_alert_ledger",
    html="""
        <div class="ledger">
            <div class="ledger-scroll" role="region" aria-label="Alertas del último lote" tabindex="0">
                <table aria-label="Bitácora de alertas">
                    <thead><tr></tr></thead>
                    <tbody></tbody>
                </table>
            </div>
            <output aria-live="polite"></output>
        </div>
    """,
    css=(ASSETS / "table.css").read_text(encoding="utf-8"),
    js=(ASSETS / "table.js").read_text(encoding="utf-8"),
)


def select_alert(rows, batch_revision):
    key = f"bitacora_{batch_revision}"
    first_valid = next((row["index"] for row in rows if row["score"] is not None), 0)
    initial = {"selected": first_valid, "filters": {}, "sort": None}
    current = (st.session_state.get(key) or {}).get("table_state") or initial
    result = render_ledger(
        key=key,
        data={"rows": rows, "state": current},
        default={"table_state": initial},
        on_table_state_change=lambda: None,
    )
    index = (result.table_state or initial).get("selected")
    return index if type(index) is int and 0 <= index < len(rows) else None
