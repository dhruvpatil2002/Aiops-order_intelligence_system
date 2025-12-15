"""
AI Ops Assistant – Order Intelligence System

What this script does (high level):
- Reads orders.csv + inventory.csv.
- Sorts orders by OrderDate, then processes Urgent before Normal (within the same date).
- For each order, allocates: fulfill_now = min(order_qty, available_stock, remaining_daily_capacity).
- Produces a decision per order: Approve / Split / Delay / Escalate (with a human-readable reason).
- Logs to BOTH console and a log file (order_intelligence.log).
- Writes outputs to out/ as JSON + CSV + a simple HTML dashboard.
- Optional: runs in watch mode to auto-process new CSV files dropped into incoming/ (using watchdog).

Key constraints enforced:
- Daily production capacity is 200 units per day.
- No negative inventory (stock is reduced only by actually fulfilled units).
"""

import os
import sys
import json
import time
import shutil
import logging
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict
from typing import Dict, List

import pandas as pd
from pandas.errors import ParserError  # raised on malformed CSV parsing in pandas [web:28]

# Optional dependency:
# If installed, the script can watch a folder and auto-run when new files appear. [web:35]
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except Exception:
    WATCHDOG_AVAILABLE = False

CAPACITY_PER_DAY = 200  # Fixed constraint: max production capacity/day

# -----------------------------------------------------------------------------
# Logging configuration
# - StreamHandler -> prints logs to console
# - FileHandler   -> writes logs to a file (order_intelligence.log)
# This is helpful for audits and client demos (shows what happened and why). [web:36]
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("order_intelligence.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("aiops-order-intel")


# -----------------------------------------------------------------------------
# DecisionRow: standard “record” for each processed order
# This ensures the output is consistent and easy to export to CSV/JSON/dashboard.
# -----------------------------------------------------------------------------
@dataclass
class DecisionRow:
    OrderID: str
    ProductCode: str
    Quantity: int
    OrderDate: str
    Priority: str
    Decision: str              # Approve / Split / Delay / Escalate
    FulfillNow: int            # how many units can be fulfilled now (today)
    Backorder: int             # remaining units delayed to later
    StockShortageFlag: bool    # True if order_qty > stock-at-decision-time
    CapacityOverloadFlag: bool # True if order_qty > remaining-capacity-at-decision-time
    Reason: str                # human-readable explanation


# -----------------------------------------------------------------------------
# Safe CSV read helper
# Client-friendly behavior:
# - If a file is missing -> log error + raise
# - If CSV is malformed  -> log parse error + raise (caught in run_once)
# -----------------------------------------------------------------------------
def _safe_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        logger.error("Missing file: %s", path)
        raise
    except ParserError as e:
        logger.error("CSV parse error in %s: %s", path, e)
        raise


# -----------------------------------------------------------------------------
# Load inventory into a dict: {ProductCode -> AvailableStock}
# If a SKU is missing later, we treat its stock as 0 (hard rule).
# -----------------------------------------------------------------------------
def load_inventory(inventory_path: str) -> Dict[str, int]:
    df = _safe_read_csv(inventory_path)
    if "ProductCode" not in df.columns or "AvailableStock" not in df.columns:
        raise ValueError("inventory.csv must have ProductCode, AvailableStock columns")

    # Ensure correct types and replace empty stock values with 0
    return dict(zip(
        df["ProductCode"].astype(str),
        df["AvailableStock"].fillna(0).astype(int),
    ))


# -----------------------------------------------------------------------------
# Load orders and normalize fields + apply sorting rule:
# - Sort by OrderDate ascending
# - For same date: Urgent first, then Normal
# - Stable tie-breaker: OrderID
# -----------------------------------------------------------------------------
def load_orders(orders_path: str) -> pd.DataFrame:
    df = _safe_read_csv(orders_path)

    required = {"OrderID", "ProductCode", "Quantity", "OrderDate", "Priority"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"orders.csv missing columns: {sorted(missing)}")

    # Convert date to real datetime; if invalid format -> raises and fails fast
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="raise")

    # Quantity must be integer
    df["Quantity"] = df["Quantity"].astype(int)

    # Priority mapping for sorting: Urgent before Normal
    df["prio_rank"] = df["Priority"].map({"Urgent": 0, "Normal": 1}).fillna(9)

    # FIFO by date, urgent first within same day
    df = df.sort_values(["OrderDate", "prio_rank", "OrderID"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Core decision engine (IMPORTANT)
#
# For each order:
# - Read current stock for SKU (0 if missing).
# - Read remaining capacity for that day (initially 200/day).
# - Allocate fulfill_now = min(qty, stock, day_capacity).
# - Decide:
#   - Approve  if fulfill_now == qty
#   - Split    if 0 < fulfill_now < qty
#   - Escalate if urgent and fulfill_now == 0 and blocked
#   - Delay    otherwise if fulfill_now == 0
#
# Then update:
# - stock[sku] -= fulfill_now
# - remaining_capacity[day] -= fulfill_now
# This ensures no negative inventory and respects capacity limits.
# -----------------------------------------------------------------------------
def decide_orders(
    orders_df: pd.DataFrame,
    stock: Dict[str, int],
    capacity_per_day: int = CAPACITY_PER_DAY,
) -> List[DecisionRow]:
    remaining_capacity = defaultdict(lambda: capacity_per_day)
    decisions: List[DecisionRow] = []

    for _, o in orders_df.iterrows():
        oid = str(o["OrderID"])
        sku = str(o["ProductCode"])
        qty = int(o["Quantity"])
        day = str(o["OrderDate"].date())
        prio = str(o["Priority"])

        # Missing SKU => 0 stock (forces Delay/Escalate)
        sku_stock = int(stock.get(sku, 0))

        # Remaining production capacity for that specific day
        day_cap = int(remaining_capacity[day])

        # Actual feasible allocation under hard constraints
        fulfill_now = min(qty, sku_stock, day_cap)
        backorder = qty - fulfill_now

        # Flags (for ops visibility)
        stock_short = qty > sku_stock
        cap_over = qty > day_cap

        # Decision + reason (human-readable)
        if fulfill_now == qty:
            decision = "Approve"
            reason = f"Fulfilled from stock ({sku_stock}) within remaining capacity ({day_cap})."
        elif fulfill_now > 0:
            decision = "Split"
            reason = f"Fulfilled {fulfill_now} now (stock {sku_stock}, capacity {day_cap}); backorder {backorder}."
        else:
            # Nothing can be fulfilled today
            if prio == "Urgent" and (stock_short or cap_over):
                decision = "Escalate"
                reason = f"Urgent but cannot fulfill today (stock {sku_stock}, capacity {day_cap}); needs manual override."
            else:
                decision = "Delay"
                reason = f"Cannot fulfill today (stock {sku_stock}, capacity {day_cap}); delay to next available day."

        # Apply allocations (critical for correctness)
        stock[sku] = sku_stock - fulfill_now
        remaining_capacity[day] = day_cap - fulfill_now

        decisions.append(DecisionRow(
            OrderID=oid,
            ProductCode=sku,
            Quantity=qty,
            OrderDate=day,
            Priority=prio,
            Decision=decision,
            FulfillNow=fulfill_now,
            Backorder=backorder,
            StockShortageFlag=bool(stock_short),
            CapacityOverloadFlag=bool(cap_over),
            Reason=reason,
        ))

        # Ops-style log line (good for audits/debugging)
        logger.info(
            "Order %s | %s | fulfill=%s backorder=%s | %s",
            oid, decision, fulfill_now, backorder, reason
        )

    return decisions


# -----------------------------------------------------------------------------
# Output writer:
# - Prints a readable table to console (mandatory logging destination option)
# - Saves JSON + CSV for integration/testing
# - Writes a simple HTML dashboard for a quick visual demo
# -----------------------------------------------------------------------------
def write_outputs(decisions: List[DecisionRow], out_dir: str = "out") -> None:
    os.makedirs(out_dir, exist_ok=True)

    df = pd.DataFrame([d.__dict__ for d in decisions])

    # Console output
    print(df.to_string(index=False))

    # JSON (machine-friendly)
    json_path = os.path.join(out_dir, "order_decisions.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([d.__dict__ for d in decisions], f, indent=2)

    # CSV (ops-friendly export)
    csv_path = os.path.join(out_dir, "order_decisions.csv")
    df.to_csv(csv_path, index=False)

    # HTML dashboard (simple, no server required)
    html_path = os.path.join(out_dir, "order_dashboard.html")
    _write_dashboard(df, html_path)

    logger.info("Wrote outputs: %s, %s, %s", json_path, csv_path, html_path)


def _write_dashboard(df: pd.DataFrame, path: str) -> None:
    """Creates a minimal HTML file showing decisions with color-coded rows."""
    def cls(decision: str) -> str:
        return str(decision).lower()

    rows = []
    for _, r in df.iterrows():
        rows.append(f"""
        <tr class="{cls(r['Decision'])}">
            <td>{r['OrderID']}</td>
            <td>{r['ProductCode']}</td>
            <td>{r['Quantity']}</td>
            <td>{r['Priority']}</td>
            <td>{r['OrderDate']}</td>
            <td>{r['Decision']}</td>
            <td>{r['FulfillNow']}</td>
            <td>{r['Backorder']}</td>
            <td>{r['StockShortageFlag']}</td>
            <td>{r['CapacityOverloadFlag']}</td>
            <td>{r['Reason']}</td>
        </tr>
        """)

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>AI Ops - Order Intelligence</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f2f2f2; }}
    .approve {{ background: #d4edda; }}
    .delay {{ background: #fff3cd; }}
    .split {{ background: #cce5ff; }}
    .escalate {{ background: #f8d7da; }}
  </style>
</head>
<body>
  <h2>AI Ops – Order Intelligence</h2>
  <div>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
  <p>Rules: capacity={CAPACITY_PER_DAY}/day; urgent prioritized within same date; no negative inventory.</p>
  <table>
    <tr>
      <th>OrderID</th><th>Product</th><th>Qty</th><th>Priority</th><th>Date</th>
      <th>Decision</th><th>FulfillNow</th><th>Backorder</th>
      <th>StockShort</th><th>CapOver</th><th>Reason</th>
    </tr>
    {''.join(rows)}
  </table>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# -----------------------------------------------------------------------------
# Single run execution:
# - returns 0 on success
# - returns 1 on failure (non-zero exit helps CI and ops automation)
# -----------------------------------------------------------------------------
def run_once(orders_path: str, inventory_path: str) -> int:
    try:
        stock = load_inventory(inventory_path)
        orders_df = load_orders(orders_path)
        decisions = decide_orders(orders_df, stock, CAPACITY_PER_DAY)
        write_outputs(decisions, out_dir="out")
        logger.info("Done. Processed %d orders.", len(decisions))
        return 0
    except (FileNotFoundError, ParserError, ValueError) as e:
        logger.exception("Run failed: %s", e)
        return 1


# -----------------------------------------------------------------------------
# Watch mode:
# When a new CSV is created in incoming/, process it automatically.
# Useful for demos where “new orders arrive” continuously. [web:35]
# -----------------------------------------------------------------------------
class IncomingOrdersHandler(FileSystemEventHandler):
    def __init__(self, inventory_path: str, archive_dir: str = "archive"):
        self.inventory_path = inventory_path
        self.archive_dir = archive_dir
        os.makedirs(self.archive_dir, exist_ok=True)

    def on_created(self, event):
        if event.is_directory:
            return

        path = event.src_path
        if not path.lower().endswith(".csv"):
            return

        # Wait briefly so the file is fully written before reading
        time.sleep(0.5)

        logger.info("Detected new file: %s", path)
        rc = run_once(path, self.inventory_path)

        # Archive the processed file (avoids reprocessing the same file)
        try:
            base = os.path.basename(path)
            dst = os.path.join(self.archive_dir, f"{int(time.time())}_{base}")
            shutil.move(path, dst)
            logger.info("Archived processed file to %s", dst)
        except Exception as e:
            logger.warning("Could not archive %s: %s", path, e)

        if rc != 0:
            logger.error("Processing failed for %s", path)


def watch_incoming(in_dir: str = "incoming", inventory_path: str = "inventory.csv") -> int:
    if not WATCHDOG_AVAILABLE:
        logger.error("watchdog not installed. Install it or run without --watch.")
        return 2

    os.makedirs(in_dir, exist_ok=True)
    handler = IncomingOrdersHandler(inventory_path=inventory_path)

    observer = Observer()
    observer.schedule(handler, in_dir, recursive=False)
    observer.start()

    logger.info("Watching folder: %s (drop new *.csv here)", in_dir)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping watcher...")
    finally:
        observer.stop()
        observer.join()

    return 0


def main():
    """
    Entry point:
    - Default: process orders.csv + inventory.csv once.
    - --watch: keep running and process any new incoming/*.csv files.
    """
    args = sys.argv[1:]
    if "--watch" in args:
        sys.exit(watch_incoming(in_dir="incoming", inventory_path="inventory.csv"))
    else:
        sys.exit(run_once("orders.csv", "inventory.csv"))


if __name__ == "__main__":
    main()
