| Path | Backbone | Source | Stage |
|---|---|---|---|
| `clip/mvtec_stage1.pth` | CLIP | MVTec-AD | Glocal Refiner |
| `clip/mvtec_stage2.pth` | CLIP | MVTec-AD | Global Voter |
| `clip/visa_stage1.pth` | CLIP | VisA | Glocal Refiner |
| `clip/visa_stage2.pth` | CLIP | VisA | Global Voter |
| `dinov2/mvtec_stage1.pth` | DINOv2 | MVTec-AD | Glocal Refiner |
| `dinov2/mvtec_stage2.pth` | DINOv2 | MVTec-AD | Global Voter |
| `dinov2/visa_stage1.pth` | DINOv2 | VisA | Glocal Refiner |
| `dinov2/visa_stage2.pth` | DINOv2 | VisA | Global Voter |
| `radio/mvtec_stage1.pth` | RADIO | MVTec-AD | Glocal Refiner |
| `radio/mvtec_stage2.pth` | RADIO | MVTec-AD | Global Voter |
| `radio/visa_stage1.pth` | RADIO | VisA | Glocal Refiner |
| `radio/visa_stage2.pth` | RADIO | VisA | Global Voter |

The benchmark scripts use these files by default and skip training. Their CLI
`--checkpoint` option still overrides the default.
