import sqlite3
c = sqlite3.connect("aegis_metrics.sqlite")
rows = c.execute(
    "SELECT run_id, tool_name, outcome, detail FROM tool_events WHERE tool_name LIKE ?",
    ("%publish%",),
).fetchall()
print(rows)
