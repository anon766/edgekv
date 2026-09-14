#!/usr/bin/env bash
# F-4: measure a real edge<->server link and emit a link_profiles.yaml entry.
#
#   ./scripts/remote/link_bench.sh <ssh-host> <profile-name> [size-MB]
#   ./scripts/remote/link_bench.sh dax@login-ice.pace.gatech.edu campus_wan 256
#
# WHY NOT PLAIN iperf3: university clusters firewall inbound connections, so an
# iperf3 server on PACE is usually unreachable and an iperf3 server on a NAT'd laptop
# is unreachable from PACE. SSH is the one channel that reliably works in both
# directions, so we measure through it and declare the caveat rather than reporting a
# number we could not actually obtain.
#
# CAVEAT, recorded in the output: SSH throughput is bounded by cipher CPU cost as well
# as by the network. Use a fast AEAD cipher (done below) and treat the result as a
# LOWER BOUND on link bandwidth. For KV transfer that is arguably the more honest
# number -- a real deployment would encrypt too -- but do not call it line rate.
set -euo pipefail

HOST="${1:?usage: link_bench.sh <ssh-host> <profile-name> [size-MB]}"
NAME="${2:?profile name, e.g. campus_wan}"
MB="${3:-256}"
CIPHER="aes128-gcm@openssh.com"    # AES-NI accelerated; minimizes the crypto bottleneck

echo "==> RTT to $HOST"
HOSTNAME_ONLY="${HOST#*@}"
PING=$(ping -c 20 -i 0.2 -q "$HOSTNAME_ONLY" 2>/dev/null | tail -1) || PING=""
if [ -n "$PING" ]; then
    RTT_MS=$(echo "$PING" | awk -F'/' '{print $5}')
    RTT_SRC="ping (20 packets, min/avg/max/mdev = $(echo "$PING" | awk -F'= ' '{print $2}'))"
else
    echo "    ICMP blocked; timing an SSH round trip instead"
    T0=$(date +%s.%N)
    for _ in $(seq 5); do ssh -o BatchMode=yes "$HOST" true; done
    T1=$(date +%s.%N)
    RTT_MS=$(echo "($T1 - $T0) / 5 * 1000" | bc -l)
    RTT_SRC="5x SSH connection setup / 5 -- INCLUDES handshake, so an OVERESTIMATE"
fi
echo "    RTT ~= ${RTT_MS} ms"

echo "==> downstream (server -> edge), ${MB} MB"
DOWN=$( { /usr/bin/time -f %e ssh -c "$CIPHER" -o BatchMode=yes "$HOST" \
          "dd if=/dev/zero bs=1M count=$MB 2>/dev/null" > /dev/null ; } 2>&1 )
DOWN_BPS=$(echo "$MB * 1048576 * 8 / $DOWN" | bc -l)
echo "    ${DOWN}s  ->  $(echo "$DOWN_BPS/1e6" | bc -l | cut -c1-6) Mb/s"

echo "==> upstream (edge -> server), ${MB} MB"
UP=$( { /usr/bin/time -f %e sh -c \
        "dd if=/dev/zero bs=1M count=$MB 2>/dev/null | ssh -c '$CIPHER' -o BatchMode=yes '$HOST' 'cat > /dev/null'" ; } 2>&1 )
UP_BPS=$(echo "$MB * 1048576 * 8 / $UP" | bc -l)
echo "    ${UP}s  ->  $(echo "$UP_BPS/1e6" | bc -l | cut -c1-6) Mb/s"

cat <<YAML

# ---- paste into calibration/link_profiles.yaml, under profiles: ----
  - name: $NAME
    measured: true
    measured_on: "$(date +%Y-%m-%d)"
    measured_by: ""
    endpoint_a: "$(hostname) ($(ip route get 1.1.1.1 2>/dev/null | awk '{print $5; exit}'))"
    endpoint_b: "$HOST"
    method: "ssh dd, $MB MB, cipher $CIPHER -- LOWER BOUND, cipher-limited"
    rtt_source: "$RTT_SRC"
    bandwidth_bps: $(printf '%.4g' "$DOWN_BPS")        # server -> edge (the direction that matters for KV fetch)
    bandwidth_up_bps: $(printf '%.4g' "$UP_BPS")       # edge -> server (KV offload)
    rtt_s: $(printf '%.4g' "$(echo "$RTT_MS / 1000" | bc -l)")
    availability: 1.0
YAML
