"""Check a fresh run of the complete paired benchmark against the paper archive."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'results' / 'paired'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=ROOT / 'reproduced' / 'paired')
    folder = parser.parse_args().directory
    if folder.resolve() == ARCHIVE.resolve():
        parser.error('Please specify the new output directory.')
    for item in ('runs', 'summary', 'paired_differences'):
        name = f'revision_{item}.csv'
        expected = ARCHIVE / name
        actual = folder / name
        if actual.read_bytes() == expected.read_bytes():
            mode = 'identical bytes'
        else:
            pd.testing.assert_frame_equal(
                pd.read_csv(expected), pd.read_csv(actual), check_exact=False,
                atol=1e-10, rtol=1e-11)
            mode = 'same table within numeric tolerance'
        print(f'{name}: {mode}')
    for stem, keys in [('validation', None), ('metadata', ('config', 'plan', 'budgets'))]:
        name = f'revision_{stem}.json'
        expected, actual = (json.loads((p / name).read_text(encoding='utf-8'))
                            for p in (ARCHIVE, folder))
        if keys:
            expected['plan'].pop('jobs')
            actual['plan'].pop('jobs')
            if any(expected[k] != actual[k] for k in keys):
                raise ValueError('Run settings differ from the paper.')
        elif not actual.get('all_required_checks_pass') or actual != expected:
            raise ValueError('Validation report differs from the paper.')
    print('Run settings and validation report match.')


if __name__ == '__main__':
    main()
