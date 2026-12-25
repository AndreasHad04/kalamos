# What is in here and where it comes from

| part | by | licence |
|---|---|---|
| the code in `kalamos/`, `exam/`, `tests/` | AndreasHad04 | MIT |
| the architecture of the 3D net (`kalamos/nets.py`, written again) | Priyank Aranke, [Studio](https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023) | MIT |
| the architecture of the planar nets (`kalamos/nets.py`, written again) | the Vesuvius Challenge, [villa](https://github.com/ScrollPrize/villa) | MIT |
| weights `kalamos_l.safetensors`, the average of Studio and of nets trained on from it | Priyank Aranke, changed by AndreasHad04 | CC BY-NC 4.0 |
| weights `kalamos_s_a.safetensors`, the average of argus-v3-ik-clean and of a net trained on from it | l1t-w1n, before that Louis De Puyfontaine and Domenico Russo, changed by AndreasHad04 | MIT |
| weights `kalamos_s_b.safetensors`, the average of Rectina m6 and of a net trained on from it | evilaliv3, changed by AndreasHad04 | MIT |
| `engine/`, kernels for RTX PRO 6000 Blackwell cards | Adam Betka, HerculeX, changed for larger windows by AndreasHad04 | MIT, see `engine/LICENSE.herculex` |

The weights were trained on data of the Vesuvius Challenge (CC BY-NC 4.0, EduceLab and the Vesuvius Challenge). `training.json` names every place.
