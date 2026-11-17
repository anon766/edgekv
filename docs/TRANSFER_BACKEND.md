# KV transfer backend contract

`edgekv.transfer_backend.KVTransferBackend` defines the asynchronous interface
for a future remote tier. Implementations provide `upload`, `fetch`, `exists`,
`Q_up`, and `Q_down`. Upload/fetch accept success and failure callbacks; failures
are also raised as `TransferFailure` values.

`SimulatedLinkBackend` is the only implementation in this change. It uses
independent uplink and downlink queues with configurable bandwidth in bytes per
second and latency in seconds. `Q_up` and `Q_down` report in-flight plus queued
work in seconds. Its process-local byte map exists only to exercise upload,
fetch, and exists semantics; it performs no network, disk, or real KV transfer.

No real backend is selected, and the vLLM KV connector is not modified.
