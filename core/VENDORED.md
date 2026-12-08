# Vendored from finance_hub

`core/paths.py` and `core/prices/` are copied unchanged from
`vHellstrom/finance_hub` at commit `b1b0804f4d97d8e75bb5abf15c0746fe55145dbf`.

Don't edit them here. Fix bugs in finance_hub and copy the files again, so the two
apps keep reading and writing the same `prices.db` the same way.

To share one price store with finance_hub, point both apps at the same data folder:

    set FINANCE_HUB_DATA=C:\path\to\finance_hub\data      (Windows)
    export FINANCE_HUB_DATA=/path/to/finance_hub/data     (macOS/Linux)

Without it, this repo keeps its own store in `data/investor/prices.db`.
