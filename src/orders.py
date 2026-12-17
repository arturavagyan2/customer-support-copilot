"""Load synthetic orders and compare promised dates; no action decisions."""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re


EVALUATION_DATE = date(2026, 12, 16)
DEFAULT_ORDERS_PATH = Path(__file__).resolve().parents[1] / 'data' / 'orders.csv'
ORDER_COLUMNS = (
    'order_id', 'customer_id', 'product_name', 'order_date',
    'promised_delivery_date', 'tracking_id', 'amount_cents', 'currency',
    'refund_eligible',
)


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    product_name: str
    order_date: date
    promised_delivery_date: date
    tracking_id: str
    amount_cents: int
    currency: str
    refund_eligible: bool


def load_orders(path: str | Path = DEFAULT_ORDERS_PATH) -> list[Order]:
    """Read the documented CSV schema into typed orders, preserving row order.

    Invalid fields, duplicate order/tracking IDs, or an empty dataset raise
    ValueError. File access errors propagate to the caller. Customer IDs may
    repeat because a customer can place multiple orders. No fixtures or external
    services are read, and the input file is never modified.
    """
    orders = []
    order_ids: set[str] = set()
    tracking_ids: set[str] = set()
    with Path(path).open(encoding='utf-8', newline='') as source:
        reader = csv.DictReader(source, strict=True)
        try:
            if reader.fieldnames != list(ORDER_COLUMNS):
                raise ValueError('CSV header must match the documented order schema')
            for row in reader:
                try:
                    if set(row) != set(ORDER_COLUMNS) or any(
                        value is None or not value.strip() for value in row.values()
                    ):
                        raise ValueError('all nine fields must be present and nonempty')
                    dates = {}
                    for field in ('order_date', 'promised_delivery_date'):
                        parsed = date.fromisoformat(row[field])
                        if parsed.isoformat() != row[field]:
                            raise ValueError(f'{field} must use YYYY-MM-DD')
                        dates[field] = parsed
                    if dates['order_date'] > dates['promised_delivery_date']:
                        raise ValueError('order_date must not follow promised_delivery_date')
                    if not re.fullmatch(r'[1-9][0-9]*', row['amount_cents']):
                        raise ValueError('amount_cents must be a positive integer')
                    if row['currency'] != 'USD':
                        raise ValueError('currency must be USD')
                    if row['refund_eligible'] not in ('true', 'false'):
                        raise ValueError('refund_eligible must be true or false')
                    if row['order_id'] in order_ids:
                        raise ValueError('duplicate order_id')
                    if row['tracking_id'] in tracking_ids:
                        raise ValueError('duplicate tracking_id')
                    order = Order(
                        order_id=row['order_id'], customer_id=row['customer_id'],
                        product_name=row['product_name'], order_date=dates['order_date'],
                        promised_delivery_date=dates['promised_delivery_date'],
                        tracking_id=row['tracking_id'], amount_cents=int(row['amount_cents']),
                        currency=row['currency'], refund_eligible=row['refund_eligible'] == 'true',
                    )
                except ValueError as exc:
                    raise ValueError(f'CSV line {reader.line_num}: {exc}') from exc
                orders.append(order)
                order_ids.add(order.order_id)
                tracking_ids.add(order.tracking_id)
        except csv.Error as exc:
            raise ValueError(f'Invalid CSV near line {reader.line_num}: {exc}') from exc
    if not orders:
        raise ValueError('Orders CSV must contain at least one order')
    return orders


def is_overdue(order: Order, evaluation_date: date = EVALUATION_DATE) -> bool:
    """Return whether the promised date has passed, independent of tracking.

    Callers supply a UTC calendar date, not a datetime or the system clock.
    This predicate does not determine escalation or refund authorization.
    """
    if type(evaluation_date) is not date:
        raise TypeError('evaluation_date must be a date, not a datetime or string')
    return evaluation_date > order.promised_delivery_date
