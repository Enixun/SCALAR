#!/usr/bin/env python3
import sys

in_path = 'input/tagger_data.tsv'
out_path = 'input/tagger_data_converted.tsv'

def convert_pattern(pat):
    toks = pat.split()
    out = []
    for i, t in enumerate(toks):
        if t == 'NM':
            if i+1 < len(toks) and toks[i+1] in ('N', 'NPL'):
                out.append('NM-A')
            else:
                out.append('NM-B')
        else:
            out.append(t)
    return ' '.join(out)

with open(in_path, 'r', encoding='utf-8') as f_in, open(out_path, 'w', encoding='utf-8') as f_out:
    for lineno, line in enumerate(f_in):
        if lineno == 0:
            f_out.write(line)
            continue
        line = line.rstrip('\n')
        cols = line.split('\t')
        if len(cols) >= 4 and cols[3].strip():
            cols[3] = convert_pattern(cols[3])
        f_out.write('\t'.join(cols) + '\n')

print('Wrote', out_path)
