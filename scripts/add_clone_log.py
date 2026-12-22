#!/usr/bin/env python3
"""add_clone_log.py: log the cell-to-clone assignment of a structured LBD run.

The structured XMLs do not log `cloneAssignment` (which clone each cell is in),
so the posterior on K says HOW MANY clones there are but not WHICH cells form
them. This script writes a copy of a structured XML that also logs it, to
<trace stem>_clones.log, every --log-every steps (default: same as the trace).

With --tag rep2 every output file name gets _rep2 (…_rep2.log, …_rep2.trees,
…_rep2_clones.log), so the copy can run as a second replicate (use another
seed) without overwriting the first run.

    python3 add_clone_log.py RUN_structured.xml --tag rep2
    -> RUN_structured_rep2.xml

Summarise with summarize_clones.py.
"""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("xml")
ap.add_argument("--tag", default="", help="suffix for this replicate, e.g. rep2 ('' = keep the file names)")
ap.add_argument("--log-every", type=int, default=None)
ap.add_argument("--output", default=None)
a = ap.parse_args()

src = Path(a.xml)
xml = src.read_text()
if 'id="cloneAssignment"' not in xml:
    sys.exit("no cloneAssignment state node: is this a structured LBD XML?")
if 'id="cloneLog"' in xml:
    sys.exit("this XML already logs cloneAssignment")

m = re.search(r'<logger id="tracelog"[^>]*fileName="([^"]+)"[^>]*logEvery="(\d+)"', xml, flags=re.S)
if not m:
    sys.exit('could not find <logger id="tracelog" fileName=... logEvery=...>')
trace_name, every = m.group(1), int(m.group(2))
every = a.log_every or every

if a.tag:
    tag = "_" + a.tag.lstrip("_")

    def retag(mm):
        name = mm.group(1)
        stem, dot, ext = name.rpartition(".")
        return f'fileName="{stem}{tag}.{ext}"' if dot else f'fileName="{name}{tag}"'

    xml = re.sub(r'fileName="([^"]+)"', retag, xml)
    trace_name = re.sub(r"\.log$", "", trace_name) + tag + ".log"

clone_file = re.sub(r"\.log$", "", trace_name) + "_clones.log"
logger = f'''    <!-- cell-to-clone assignment (one integer per cell, cell order = tree taxa
         numbering in the .trees Translate block); see summarize_clones.py -->
    <logger id="cloneLog" spec="beast.base.inference.Logger"
            fileName="{clone_file}" logEvery="{every}">
        <log idref="cloneAssignment"/>
    </logger>

'''
i = xml.find('<run id="mcmc"')
if i < 0:
    sys.exit('could not find <run id="mcmc">')
i = xml.rfind("\n", 0, i) + 1
xml = xml[:i] + logger + xml[i:]
xml, n = re.subn(r'(\n([ \t]*)<logger idref="treelog"/>)',
                 r'\1\n\2<logger idref="cloneLog"/>', xml, count=1)
if n != 1:
    sys.exit('could not find <logger idref="treelog"/> inside <run>')

out = Path(a.output) if a.output else (
    src.with_name(src.stem + ("_" + a.tag.lstrip("_") if a.tag else "_clones") + ".xml"))
out.write_text(xml)
print(f"wrote {out}")
print(f"  clone log: {clone_file} (every {every} steps)")
if a.tag:
    print(f"  all output files tagged _{a.tag.lstrip('_')}: run it with a different seed")
