"""Parse pcaps and group bidirectional TCP/UDP flows with client/server inference.

Paper LSTM only: pair with MLP-RF dominant_flow_key matching in lstm_train (no PTR,
no pick_primary_flow). Same logic as repo-root flow_extract.py — keep in sync if you
change flow grouping.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import Dict, List, Optional, Tuple

from scapy.all import IP, TCP, UDP  # noqa: F401 — layers register dissectors
from scapy.all import Packet, rdpcap


def _ip_int(s: str) -> int:
    return int(ip_address(s))


def _is_private(s: str) -> bool:
    try:
        return ip_address(s).is_private or ip_address(s).is_loopback
    except ValueError:
        return True


def _flow_endpoints(proto: int, src: str, sport: int, dst: str, dport: int) -> Tuple[Tuple[str, int], Tuple[str, int]]:
    a, b = (src, sport), (dst, dport)
    return tuple(sorted((a, b), key=lambda e: (_ip_int(e[0]), e[1])))


@dataclass
class FlowRecord:
    proto: int  # 6 TCP, 17 UDP
    packets: List[Packet] = field(default_factory=list)
    client: Optional[Tuple[str, int]] = None  # (ip, port)
    server: Optional[Tuple[str, int]] = None


def _flow_key(proto: int, src: str, sport: int, dst: str, dport: int) -> Tuple:
    e1, e2 = _flow_endpoints(proto, src, sport, dst, dport)
    return (proto, e1, e2)


def _infer_client_server_tcp(pkts: List[Packet]) -> Optional[Tuple[Tuple[str, int], Tuple[str, int]]]:
    for p in pkts:
        if IP not in p or TCP not in p:
            continue
        ip = p[IP]
        tcp = p[TCP]
        flags = int(tcp.flags)
        syn = flags & 0x02
        ack = flags & 0x10
        if syn and not ack:
            client = (ip.src, int(tcp.sport))
            server = (ip.dst, int(tcp.dport))
            return client, server
    for p in pkts:
        if IP not in p or TCP not in p:
            continue
        ip = p[IP]
        tcp = p[TCP]
        a, b = (ip.src, int(tcp.sport)), (ip.dst, int(tcp.dport))
        if _is_private(a[0]) and not _is_private(b[0]):
            return a, b
        if _is_private(b[0]) and not _is_private(a[0]):
            return b, a
    return None


def _infer_client_server_udp(pkts: List[Packet]) -> Optional[Tuple[Tuple[str, int], Tuple[str, int]]]:
    if not pkts:
        return None
    p0 = pkts[0]
    if IP not in p0 or UDP not in p0:
        return None
    ip = p0[IP]
    udp = p0[UDP]
    a, b = (ip.src, int(udp.sport)), (ip.dst, int(udp.dport))
    if _is_private(a[0]) and not _is_private(b[0]):
        return a, b
    if _is_private(b[0]) and not _is_private(a[0]):
        return b, a
    return a, b


def extract_flows(path: str) -> Dict[Tuple, FlowRecord]:
    pkts = rdpcap(path)
    buckets: Dict[Tuple, List[Packet]] = defaultdict(list)
    for p in pkts:
        if IP not in p:
            continue
        ip = p[IP]
        if TCP in p:
            tcp = p[TCP]
            k = _flow_key(6, ip.src, int(tcp.sport), ip.dst, int(tcp.dport))
            buckets[k].append(p)
        elif UDP in p:
            udp = p[UDP]
            k = _flow_key(17, ip.src, int(udp.sport), ip.dst, int(udp.dport))
            buckets[k].append(p)

    out: Dict[Tuple, FlowRecord] = {}
    for k, plist in buckets.items():
        plist.sort(key=lambda x: float(x.time))
        proto = k[0]
        fr = FlowRecord(proto=proto, packets=plist)
        if proto == 6:
            cs = _infer_client_server_tcp(plist)
        else:
            cs = _infer_client_server_udp(plist)
        if cs:
            fr.client, fr.server = cs
        out[k] = fr
    return out
