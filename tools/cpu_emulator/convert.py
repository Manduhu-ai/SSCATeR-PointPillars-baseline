#!/usr/bin/env python3
import os
import re
import sys

SYNC_PRIMS = ("__syncthreads", "__ballot_sync", "__shfl_sync")

def find_matching(s, i, open_ch, close_ch):
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_ch:
            depth += 1
        elif s[j] == close_ch:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced")

def kernel_sync_table(texts):
    table = {}
    device_sync = set()
    for t in texts:
        for m in re.finditer(r"__device__[^;{]*?\b(\w+)\s*\(", t):
            brace = t.find("{", m.end())
            semi = t.find(";", m.end())
            if brace < 0 or (0 <= semi < brace):
                continue
            body = t[brace:find_matching(t, brace, "{", "}") + 1]
            if any(p in body for p in SYNC_PRIMS):
                device_sync.add(m.group(1))
    for t in texts:
        for m in re.finditer(r"__global__\s+void\s+(\w+)\s*\(", t):
            brace = t.find("{", m.end())
            body = t[brace:find_matching(t, brace, "{", "}") + 1]
            uses = any(p in body for p in SYNC_PRIMS) or any(re.search(r"\b%s\s*\(" % d, body) for d in device_sync)
            table[m.group(1)] = uses
    return table

def convert(text, table):
    out = []
    pos = 0
    pat = re.compile(r"([A-Za-z_]\w*)\s*<<<")
    while True:
        m = pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        name = m.group(1)
        if name not in table:
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        cfg_start = m.end()
        cfg_end = text.find(">>>", cfg_start)
        cfg = text[cfg_start:cfg_end]
        paren = text.find("(", cfg_end + 3)
        close = find_matching(text, paren, "(", ")")
        args = text[paren + 1:close]
        parts = []
        depth = 0
        cur = ""
        for ch in cfg:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
        grid, block = parts[0].strip(), parts[1].strip()
        sync = "true" if table[name] else "false"
        out.append(text[pos:m.start()])
        out.append("emu::launch(%s, %s, %s, [&]() { %s(%s); })" % (sync, grid, block, name, args))
        pos = close + 1
    return "".join(out)

def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    files = [f for f in os.listdir(src) if f.endswith((".cu", ".cuh"))]
    texts = {f: open(os.path.join(src, f)).read() for f in files}
    table = kernel_sync_table(texts.values())
    for f, t in texts.items():
        open(os.path.join(dst, f), "w").write(convert(t, table))
    print("kernels:", ", ".join("%s%s" % (k, "*" if v else "") for k, v in sorted(table.items())), "(* = fibre mode)")

if __name__ == "__main__":
    main()
