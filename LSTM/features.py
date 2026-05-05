"""Per-packet feature vectors without L7 payload bytes; IPs not embedded (direction only).

Paper bundle copy — same as repo-root features.py; keep in sync if you edit either.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from scapy.all import IP, TCP, UDP
from scapy.packet import Packet

N_FEAT = 27


def _log1p(x: float) -> float:
    return math.log1p(max(0.0, x))


def _rel32(a: int, base: Optional[int]) -> float:
    if base is None:
        return 0.0
    return float((a - base) & 0xFFFFFFFF) / 1_000_000.0


def flow_to_matrix(
    packets: List[Packet],
    client: Tuple[str, int],
) -> np.ndarray:
    """
    Shape [T, N_FEAT]. Rows are time-ordered packets in the bidirectional flow.
    No raw IP addresses; direction 1 = client->server, 0 = server->client.
    """
    if not packets:
        return np.zeros((0, N_FEAT), dtype=np.float32)

    cip, _ = client
    t0 = float(packets[0].time)

    base_seq_c2s: Optional[int] = None
    base_seq_s2c: Optional[int] = None
    base_ack_c2s: Optional[int] = None
    base_ack_s2c: Optional[int] = None
    last_c2s_payload_time: Optional[float] = None

    last_udp_payload_len: Optional[int] = None
    udp_payload_same_run = 0
    last_udp_ip_len: Optional[int] = None
    udp_ip_len_same_run = 0

    rows: List[np.ndarray] = []
    prev_t = t0
    row_idx = 0
    n_pkt = len(packets)

    for i, p in enumerate(packets):
        if IP not in p:
            continue
        ip = p[IP]
        dt = max(0.0, float(p.time) - prev_t)
        prev_t = float(p.time)

        is_tcp = TCP in p
        is_udp = UDP in p
        ttl_n = float(ip.ttl) / 255.0
        iplen = int(ip.len)
        iplen_log = _log1p(iplen)
        ihl_n = min(1.0, float(ip.ihl * 4) / 60.0)
        dont_frag = 1.0 if (int(ip.flags) & 0x2) else 0.0

        c2s = 1.0 if ip.src == cip else 0.0

        tcp_win = 0.0
        tcp_plen = 0.0
        tcp_hdr = 0.0
        syn = ack = psh = fin = rst = 0.0
        rel_seq = 0.0
        rel_ack = 0.0
        udp_len_log = 0.0
        rtt = 0.0

        udp_pl_run_norm = 0.0
        udp_same_as_prev = 0.0
        udp_ip_run_norm = 0.0

        if is_tcp:
            last_udp_payload_len = None
            udp_payload_same_run = 0
            last_udp_ip_len = None
            udp_ip_len_same_run = 0
            tcp = p[TCP]
            tcp_hdr = float(tcp.dataofs * 4) if tcp.dataofs else 20.0
            flags = int(tcp.flags)
            syn = 1.0 if flags & 0x02 else 0.0
            ack = 1.0 if flags & 0x10 else 0.0
            psh = 1.0 if flags & 0x08 else 0.0
            fin = 1.0 if flags & 0x01 else 0.0
            rst = 1.0 if flags & 0x04 else 0.0
            ih_bytes = int(ip.ihl) * 4
            payload_len = max(0, iplen - ih_bytes - int(tcp_hdr))
            tcp_plen = _log1p(payload_len)
            tcp_win = min(1.0, float(tcp.window) / 65535.0)

            seq = int(tcp.seq)
            ack_num = int(tcp.ack)
            if c2s > 0.5:
                if base_seq_c2s is None:
                    base_seq_c2s = seq
                if flags & 0x10 and base_ack_c2s is None:
                    base_ack_c2s = ack_num
                rel_seq = _rel32(seq, base_seq_c2s)
                rel_ack = _rel32(ack_num, base_ack_c2s) if base_ack_c2s is not None else 0.0
                if payload_len > 0:
                    last_c2s_payload_time = float(p.time)
            else:
                if base_seq_s2c is None:
                    base_seq_s2c = seq
                if flags & 0x10 and base_ack_s2c is None:
                    base_ack_s2c = ack_num
                rel_seq = _rel32(seq, base_seq_s2c)
                rel_ack = _rel32(ack_num, base_ack_s2c) if base_ack_s2c is not None else 0.0
                if ack and last_c2s_payload_time is not None and payload_len == 0:
                    rtt = max(0.0, float(p.time) - last_c2s_payload_time)

        elif is_udp:
            udp = p[UDP]
            ulen = int(udp.len)
            pl_udp = max(0, ulen - 8)
            udp_len_log = _log1p(pl_udp)
            tcp_plen = udp_len_log
            if last_udp_payload_len is not None and pl_udp == last_udp_payload_len:
                udp_payload_same_run += 1
                udp_same_as_prev = 1.0
            else:
                udp_payload_same_run = 1
            last_udp_payload_len = pl_udp
            if last_udp_ip_len is not None and iplen == last_udp_ip_len:
                udp_ip_len_same_run += 1
            else:
                udp_ip_len_same_run = 1
            last_udp_ip_len = iplen
            udp_pl_run_norm = min(1.0, float(udp_payload_same_run) / 48.0)
            udp_ip_run_norm = min(1.0, float(udp_ip_len_same_run) / 48.0)
        else:
            last_udp_payload_len = None
            udp_payload_same_run = 0
            last_udp_ip_len = None
            udp_ip_len_same_run = 0

        feat = np.zeros(N_FEAT, dtype=np.float32)
        feat[0] = _log1p(dt * 1000.0)
        feat[1] = c2s
        feat[2] = iplen_log
        feat[3] = ttl_n
        feat[4] = 1.0 if is_tcp else 0.0
        feat[5] = 1.0 if is_udp else 0.0
        feat[6] = tcp_win
        feat[7] = tcp_plen
        feat[8] = syn
        feat[9] = ack
        feat[10] = psh
        feat[11] = fin
        feat[12] = rst
        feat[13] = min(1.0, tcp_hdr / 60.0)
        feat[14] = rel_seq
        feat[15] = rel_ack
        feat[16] = udp_len_log
        feat[17] = _log1p(rtt * 1000.0)
        feat[18] = float(row_idx) / max(1.0, float(n_pkt - 1))
        feat[19] = _log1p(float(p.time) - t0)
        feat[20] = ihl_n
        feat[21] = dont_frag
        feat[22] = float(int(ip.id) & 0xFFFF) / 65535.0
        feat[23] = _log1p(float(ip.frag))
        feat[24] = udp_pl_run_norm
        feat[25] = udp_same_as_prev
        feat[26] = udp_ip_run_norm
        rows.append(feat)
        row_idx += 1

    if not rows:
        return np.zeros((0, N_FEAT), dtype=np.float32)
    return np.stack(rows, axis=0)
