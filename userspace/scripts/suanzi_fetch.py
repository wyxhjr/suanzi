#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""Fetch training samples from suanzi via generic netlink.

This tool will work after booting a kernel that includes suanzi and registers
its genetlink family `suanzi`.

It relies on pyroute2.
"""

import argparse
import json

from pyroute2.netlink.generic import GenericNetlinkSocket


SUANZI_GENL_NAME = 'suanzi'
SUANZI_GENL_VERSION = 1

# Commands (keep in sync with drivers/suanzi/include/suanzi_nl.h)
SUANZI_NL_CMD_DATA_DUMP = 13

# Top-level attrs
SUANZI_NL_ATTR_DATA_CHANNEL_ID = 7
SUANZI_NL_ATTR_DATA_SAMPLES = 8

# Nested sample attrs (enum suanzi_nl_sample_attr)
SUANZI_NL_SAMPLE_ATTR_MODEL_ID = 1
SUANZI_NL_SAMPLE_ATTR_TIMESTAMP = 2
SUANZI_NL_SAMPLE_ATTR_SAMPLE_ID = 3
SUANZI_NL_SAMPLE_ATTR_INPUT_SIZE = 4
SUANZI_NL_SAMPLE_ATTR_OUTPUT_SIZE = 5
SUANZI_NL_SAMPLE_ATTR_INPUT = 6
SUANZI_NL_SAMPLE_ATTR_OUTPUT = 7


def sample_from_attrs(attrs):
    sample = {}
    for k, v in attrs:
        if k == SUANZI_NL_SAMPLE_ATTR_MODEL_ID:
            sample['model_id'] = int(v)
        elif k == SUANZI_NL_SAMPLE_ATTR_TIMESTAMP:
            sample['timestamp'] = int(v)
        elif k == SUANZI_NL_SAMPLE_ATTR_SAMPLE_ID:
            sample['sample_id'] = int(v)
        elif k == SUANZI_NL_SAMPLE_ATTR_INPUT_SIZE:
            sample['input_size'] = int(v)
        elif k == SUANZI_NL_SAMPLE_ATTR_OUTPUT_SIZE:
            sample['output_size'] = int(v)
        elif k == SUANZI_NL_SAMPLE_ATTR_INPUT:
            sample['input'] = bytes(v).hex()
        elif k == SUANZI_NL_SAMPLE_ATTR_OUTPUT:
            sample['output'] = bytes(v).hex()
    return sample


def main():
    ap = argparse.ArgumentParser(description='Fetch suanzi training samples (genetlink dump)')
    ap.add_argument('--channel-id', type=int, default=1)
    ap.add_argument('--out', default='samples.jsonl')
    args = ap.parse_args()

    with GenericNetlinkSocket() as s:
        s.bind(SUANZI_GENL_NAME, None)

        # Request dump
        msg = {
            'cmd': SUANZI_NL_CMD_DATA_DUMP,
            'version': SUANZI_GENL_VERSION,
            'attrs': [
                [SUANZI_NL_ATTR_DATA_CHANNEL_ID, args.channel_id],
            ],
        }

        # nlm_request returns iterator of replies
        replies = s.nlm_request(msg, msg_flags=0x300)  # NLM_F_REQUEST | NLM_F_DUMP

        count = 0
        with open(args.out, 'w', encoding='ascii') as f:
            for rep in replies:
                for attr_id, attr_val in rep.get('attrs', []):
                    if attr_id != SUANZI_NL_ATTR_DATA_SAMPLES:
                        continue
                    # attr_val is a list of nested attrs for one sample per msg
                    # Our kernel dumpit implementation sends one sample per message
                    if isinstance(attr_val, list) and attr_val and isinstance(attr_val[0], (list, tuple)):
                        sample = sample_from_attrs(attr_val)
                        f.write(json.dumps(sample) + '\n')
                        count += 1
                    elif isinstance(attr_val, dict) or isinstance(attr_val, list):
                        # Handle case where nested attrs might be in different format
                        sample = sample_from_attrs(attr_val if isinstance(attr_val, list) else attr_val.get('attrs', []))
                        if sample:  # Only write if we got valid sample data
                            f.write(json.dumps(sample) + '\n')
                            count += 1

        print(f'Wrote {count} samples to {args.out}')


if __name__ == '__main__':
    main()
