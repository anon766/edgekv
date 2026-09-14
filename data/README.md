# data/

Gitignored except `manifest.yaml` and this file. ~1.1 GB when populated.

```bash
./scripts/fetch_traces.sh
./scripts/verify_data.sh
```

Never commit trace data. If `verify_data.sh` reports MISMATCH, stop — do not run
experiments on inputs that don't match the manifest.
