"""Verify-host roster text with one host's `waived` map added, for the contract and checker tests."""

import json


def with_waived(roster_text: str, waived: dict[str, str], host: str = 'box') -> str:
    head, tail = roster_text.split(f'  {host}:\n', 1)
    return f'{head}  {host}:\n    waived: {json.dumps(waived)}\n{tail}'
