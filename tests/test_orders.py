"""Standard-library tests: python3 -m unittest discover -s tests -v."""

import csv
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

from src.orders import DEFAULT_ORDERS_PATH, EVALUATION_DATE, ORDER_COLUMNS, is_overdue, load_orders


class OrderLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'orders.csv'
        with DEFAULT_ORDERS_PATH.open(newline='', encoding='utf-8') as source:
            self.rows = list(csv.DictReader(source))

    def write_rows(self, rows, columns=ORDER_COLUMNS):
        with self.path.open('w', newline='', encoding='utf-8') as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return self.path

    def test_loads_all_nine_orders_and_converts_types(self):
        orders = load_orders()
        self.assertEqual([o.order_id for o in orders], [f'ORD-{i:03}' for i in range(1, 10)])
        self.assertEqual(orders[0].product_name, 'Adjustable Desk Lamp')
        self.assertEqual(orders[0].tracking_id, 'TRK-001')
        self.assertEqual(orders[0].customer_id, 'CUS-001')
        self.assertEqual(orders[0].currency, 'USD')
        self.assertEqual(orders[0].order_date, date(2026, 12, 10))
        self.assertEqual(orders[0].promised_delivery_date, date(2026, 12, 18))
        self.assertEqual(orders[5].amount_cents, 18900)
        self.assertIs(type(orders[5].amount_cents), int)
        self.assertIs(orders[5].refund_eligible, True)
        self.assertIs(orders[7].refund_eligible, False)

    def test_explicit_path_and_quoted_product(self):
        row = dict(self.rows[0], product_name='Travel Mug, "Midnight"')
        path = self.write_rows([row])
        original = path.read_bytes()
        self.assertEqual(load_orders(str(path))[0].product_name, row['product_name'])
        self.assertEqual(path.read_bytes(), original)

    def test_repeated_customer_is_allowed(self):
        rows = [self.rows[0], dict(self.rows[1], customer_id=self.rows[0]['customer_id'])]
        self.assertEqual(len(load_orders(self.write_rows(rows))), 2)

    def test_invalid_fields_raise_with_line_number(self):
        cases = {
            'amount_cents': ['0', '-1', '1.5', 'abc', '1e3'],
            'currency': ['EUR', 'usd'],
            'refund_eligible': ['False', 'yes', '1'],
            'order_date': ['2026-02-30', '20261208', '2026-12-19'],
            'promised_delivery_date': ['2026-13-01', '2026-12-18T00:00:00'],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    path = self.write_rows([dict(self.rows[0], **{field: value})])
                    with self.assertRaisesRegex(ValueError, 'CSV line 2:'):
                        load_orders(path)

    def test_empty_fields_are_rejected(self):
        for field in ORDER_COLUMNS:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, 'nonempty'):
                    load_orders(self.write_rows([dict(self.rows[0], **{field: ''})]))

    def test_duplicate_identifiers_are_rejected(self):
        for field in ('order_id', 'tracking_id'):
            with self.subTest(field=field):
                rows = [self.rows[0], dict(self.rows[1], **{field: self.rows[0][field]})]
                with self.assertRaisesRegex(ValueError, f'duplicate {field}'):
                    load_orders(self.write_rows(rows))

    def test_bad_headers_and_empty_files_are_rejected(self):
        for contents in ('', 'order_id\nORD-001\n', ','.join(reversed(ORDER_COLUMNS)) + '\n'):
            with self.subTest(contents=contents):
                self.path.write_text(contents)
                with self.assertRaisesRegex(ValueError, 'header'):
                    load_orders(self.path)
        with self.assertRaisesRegex(ValueError, 'at least one'):
            load_orders(self.write_rows([]))

    def test_wrong_row_width_and_malformed_csv_are_rejected(self):
        header = ','.join(ORDER_COLUMNS) + '\n'
        valid = ','.join(self.rows[0][field] for field in ORDER_COLUMNS)
        for row in (valid + ',extra', valid.rsplit(',', 1)[0], '"unterminated'):
            with self.subTest(row=row):
                self.path.write_text(header + row + '\n')
                with self.assertRaises(ValueError):
                    load_orders(self.path)

    def test_missing_file_propagates(self):
        with self.assertRaises(FileNotFoundError):
            load_orders(self.path)


class OverdueTests(unittest.TestCase):
    def test_all_nine_scenarios_at_fixed_date(self):
        self.assertEqual(EVALUATION_DATE, date(2026, 12, 16))
        for order in load_orders():
            with self.subTest(order_id=order.order_id):
                self.assertEqual(is_overdue(order), order.order_id not in ('ORD-001', 'ORD-009'))

    def test_before_on_and_after_promised_date(self):
        order = load_orders()[8]
        self.assertFalse(is_overdue(order, date(2026, 12, 15)))
        self.assertFalse(is_overdue(order, date(2026, 12, 16)))
        self.assertTrue(is_overdue(order, date(2026, 12, 17)))

    def test_month_and_year_boundaries(self):
        order = load_orders()[0]
        for promise, evaluation in ((date(2026,12,31), date(2027,1,1)), (date(2028,2,29), date(2028,3,1))):
            with self.subTest(promise=promise):
                self.assertTrue(is_overdue(replace(order, promised_delivery_date=promise), evaluation))

    def test_rejects_datetime_and_string_evaluation(self):
        order = load_orders()[0]
        for value in (datetime(2026,12,16), '2026-12-16', None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, 'evaluation_date'):
                    is_overdue(order, value)


if __name__ == '__main__':
    unittest.main()
