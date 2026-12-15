# Window Example

This note shows how raw InSDN flows become a sliding window for the GRU model.

## 1. One Flow Record

A single-flow model (like the basic Random Forest) only looks at one row at a time.
Below is an example `DDoS` flow targeting `192.168.20.134`:

| Column | Value | Meaning |
|---|---|---|
| `Src IP` | `122.37.162.153` | Source IP (spoofed during DDoS) |
| `Dst IP` | `192.168.20.134` | Target host in the SDN |
| `Timestamp` | `2020-02-04 15:20:00` | Flow timestamp (minute resolution) |
| `Flow Duration` | `1` | Duration in microseconds |
| `Tot Fwd Pkts` | `0` | Forward packet count |
| `Flow Pkts/s` | `2,000,000.0` | Packets per second |
| `SYN Flag Cnt` | `0` | TCP SYN flag count |
| `Label` | `DDoS` | Ground-truth class |

IPs, ports, `Flow ID`, and `Timestamp` are never passed as features so the model cannot memorize the testbed.

## 2. Window of 5 Flows (`W = 5`)

In a DDoS attack, the source IP changes on almost every flow, while all flows hit the same victim `Dst IP`.
So we sort flows by time and group them by `Dst IP`. Each sample is the last `W` flows to that destination:

| Step | Src IP | Dst IP | Timestamp | Flow Duration | Tot Fwd Pkts | Flow Pkts/s | Label |
|---|---|---|---|---:|---:|---:|---|
| `t1` (oldest) | `122.37.162.153` | `192.168.20.134` | 15:20:00 | 1 | 0 | 2,000,000.0 | `DDoS` |
| `t2` | `62.74.175.18` | `192.168.20.134` | 15:20:00 | 2 | 0 | 1,000,000.0 | `DDoS` |
| `t3` | `53.128.39.43` | `192.168.20.134` | 15:20:00 | 3 | 0 | 666,666.7 | `DDoS` |
| `t4` | `136.77.199.47` | `192.168.20.134` | 15:20:00 | 4 | 0 | 500,000.0 | `DDoS` |
| `t5` (latest) | `161.113.255.201` | `192.168.20.134` | 15:20:00 | 11 | 0 | 181,818.2 | `DDoS` |

- **Window label:** `DDoS` (always the label of the latest flow `t5`).
- **Padding:** If fewer than `W` earlier flows exist for that `Dst IP`, the start of the window is padded with zeros (which equals the average flow after `StandardScaler`).
- **Split safety:** Any window containing flows from another split (e.g. train + test) is dropped.

## 3. How the GRU Reads the Window

1. Input shape is `(5, 65)`: 5 flows in time order, 65 scaled features each.
2. The GRU reads `t1` through `t5` and updates its hidden state at each step.
3. The final hidden state `h5` goes through dropout and a linear layer to output 8 class scores.
4. `argmax` picks the predicted class (`DDoS`).
