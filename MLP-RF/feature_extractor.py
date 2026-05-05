import os
import glob
import numpy as np
import pandas as pd
from collections import Counter
from scapy.all import rdpcap, IP, TCP, UDP

NOISE_PORTS = {8009}  # Ignore traffic from these ports

# final_paper_models/AI and NORMAL; tabular outputs in this folder (MLP-RF/).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PAPER_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
_DATA_DIR = os.path.join(_SCRIPT_DIR, "data")
os.makedirs(_DATA_DIR, exist_ok=True)
_NETWORK_CSV = os.path.join(_DATA_DIR, "network_data.csv")
_DOMINANT_FLOWS_CSV = os.path.join(_DATA_DIR, "dominant_flows.csv")


def flow_key_tcp(pkt):
    source = (pkt[IP].src, pkt[TCP].sport)
    dest = (pkt[IP].dst, pkt[TCP].dport)
    return (min(source, dest), max(source, dest))


def flow_key_udp(pkt):
    source = (pkt[IP].src, pkt[UDP].sport)
    dest = (pkt[IP].dst, pkt[UDP].dport)
    return (min(source, dest), max(source, dest))


def _format_flow_key(key: tuple) -> str:
    (a, b) = key
    return f"{a[0]}:{a[1]} <-> {b[0]}:{b[1]}"


def extract(pcap_path: str, label: int, pcap_id: int) -> tuple[dict | None, dict]:
    """
    Returns (feature_row_or_None, dominant_flow_row).
    dominant_flow_row is always present (includes status) for every attempted PCAP.
    """
    base = os.path.basename(pcap_path)

    def meta(**kwargs: object) -> dict:
        row = {
            "filename": base,
            "label": label,
            "pcap_id": pcap_id,
            "transport": "",
            "dominant_flow_key": "",
            "n_packets": 0,
            "n_bytes_dominant": 0,
            "status": "ok",
        }
        row.update(kwargs)
        return row

    raw = rdpcap(pcap_path)

    tcp_pkts = [
        pkt
        for pkt in raw
        if IP in pkt
        and TCP in pkt
        and pkt[TCP].sport not in NOISE_PORTS
        and pkt[TCP].dport not in NOISE_PORTS
    ]

    udp_pkts = [
        pkt
        for pkt in raw
        if IP in pkt
        and UDP in pkt
        and pkt[UDP].sport not in NOISE_PORTS
        and pkt[UDP].dport not in NOISE_PORTS
    ]

    quic_pkts = [pkt for pkt in udp_pkts if pkt[UDP].sport == 443 or pkt[UDP].dport == 443]
    all_pkts = tcp_pkts + udp_pkts

    if len(all_pkts) < 10:
        print(f"[SKIP] {base}: only {len(all_pkts)} pkts")
        return None, meta(status="skip_too_few_session_pkts", n_packets=len(all_pkts))

    tcp_flows: dict = {}
    for pkt in tcp_pkts:
        tcp_flows.setdefault(flow_key_tcp(pkt), []).append(pkt)

    quic_flows: dict = {}
    for pkt in quic_pkts:
        quic_flows.setdefault(flow_key_udp(pkt), []).append(pkt)

    if not tcp_flows and not quic_flows:
        print(f"[SKIP] {base}: no qualifying flows")
        return None, meta(status="skip_no_tcp_or_quic_flows")

    tcp443 = {k: v for k, v in tcp_flows.items() if k[0][1] == 443 or k[1][1] == 443}

    if quic_flows:
        candidate_flows = quic_flows
        transport = "QUIC_UDP443"
    elif tcp443:
        candidate_flows = tcp443
        transport = "TCP_443"
    elif tcp_flows:
        candidate_flows = tcp_flows
        transport = "TCP"
    else:
        print(f"[SKIP] {base}: no qualifying flows")
        return None, meta(status="skip_no_candidate_flows")

    best_key = None
    best_bytes = -1
    for k, pkts in candidate_flows.items():
        b = sum(len(p) for p in pkts)
        if b > best_bytes:
            best_bytes = b
            best_key = k

    assert best_key is not None
    largest_flow = sorted(candidate_flows[best_key], key=lambda x: float(x.time))

    lengths = np.array([len(pkt) for pkt in largest_flow])
    times = np.array([float(pkt.time) for pkt in largest_flow])

    order = np.argsort(times)
    lengths = lengths[order]
    times = times[order]

    iats = np.diff(times)
    duration = float(times[-1] - times[0]) if len(times) > 1 else 1.0

    mean_len = float(np.mean(lengths))
    std_len = float(np.std(lengths))
    avg_iat = float(np.mean(iats)) if len(iats) > 0 else 0.0
    std_iat = float(np.std(iats)) if len(iats) > 0 else 0.0
    bit_rate = (lengths.sum() * 8) / duration if duration > 0 else 0.0

    local_ip = Counter(pkt[IP].src for pkt in largest_flow).most_common(1)[0][0]

    down_pkts = [pkt for pkt in largest_flow if pkt[IP].src != local_ip]
    if len(down_pkts) > 2:
        incoming_times = np.array(sorted(float(pkt.time) for pkt in down_pkts))
        incoming_iats = np.diff(incoming_times)
        avg_incoming_iat = np.mean(incoming_iats)
        download_cv = (
            float(np.std(incoming_iats) / avg_incoming_iat) if avg_incoming_iat > 0 else 0.0
        )
    else:
        download_cv = 0.0

    all_times = sorted(float(p.time) for p in all_pkts)
    all_iats = np.diff(all_times)
    session_avg_iat = float(np.mean(all_iats)) if len(all_iats) > 0 else 0.0

    total_session_bytes = sum(len(p) for p in all_pkts)
    dominant_flow_bytes = int(lengths.sum())
    dominant_flow_byte_ratio = (
        dominant_flow_bytes / total_session_bytes if total_session_bytes > 0 else 0.0
    )

    feat = {
        "filename": base,
        "mean_len": mean_len,
        "std_len": std_len,
        "avg_iat": avg_iat,
        "std_iat": std_iat,
        "bit_rate": bit_rate,
        "duration": duration,
        "download_cv": download_cv,
        "session_avg_iat": session_avg_iat,
        "dominant_flow_byte_ratio": dominant_flow_byte_ratio,
        "pcap_id": pcap_id,
        "label": label,
    }

    dom = meta(
        transport=transport,
        dominant_flow_key=_format_flow_key(best_key),
        n_packets=len(largest_flow),
        n_bytes_dominant=dominant_flow_bytes,
        status="ok",
    )
    return feat, dom


def main() -> None:
    _ai = os.path.join(_PAPER_ROOT, "AI")
    _normal = os.path.join(_PAPER_ROOT, "NORMAL")
    ai_files = sorted(
        glob.glob(os.path.join(_ai, "*.pcap")) + glob.glob(os.path.join(_ai, "*.pcapng"))
    )
    normal_files = sorted(
        glob.glob(os.path.join(_normal, "*.pcap"))
        + glob.glob(os.path.join(_normal, "*.pcapng"))
    )

    print(f"Found {len(ai_files)} AI files and {len(normal_files)} Normal files")

    rows: list[dict] = []
    dom_rows: list[dict] = []
    pcap_id = 0

    for f in ai_files:
        print(f"[AI]   {os.path.basename(f)}")
        r, d = extract(f, label=1, pcap_id=pcap_id)
        dom_rows.append(d)
        if r:
            rows.append(r)
        pcap_id += 1

    for f in normal_files:
        print(f"[NORM] {os.path.basename(f)}")
        r, d = extract(f, label=0, pcap_id=pcap_id)
        dom_rows.append(d)
        if r:
            rows.append(r)
        pcap_id += 1

    df = pd.DataFrame(rows)
    df.to_csv(_NETWORK_CSV, index=False)

    pd.DataFrame(dom_rows).to_csv(_DOMINANT_FLOWS_CSV, index=False)

    print(f"\nSaved {_NETWORK_CSV}")
    print(f"Saved {_DOMINANT_FLOWS_CSV}")
    print(f"Sessions : {len(df)}  ({(df.label==1).sum()} AI / {(df.label==0).sum()} Normal)")


if __name__ == "__main__":
    main()
