from __future__ import annotations

from pathlib import Path

from yacs.config import CfgNode as CN


_C = CN()

_C.MODEL = CN()
_C.MODEL.CHECKPOINT_PATH = "checkpoint/sam3.pt"
_C.MODEL.DEVICE = "cuda"
_C.MODEL.IMAGE_SIZE = 1008
_C.MODEL.COMPILE = False
_C.MODEL.PIPELINE = "grounding"

_C.DATA = CN()
_C.DATA.ROOT = "../datasets/Kvasir-SEG"
_C.DATA.SPLIT_MODE = "file"
_C.DATA.TRAIN_RATIO = 0.8
_C.DATA.VAL_RATIO = 0.0
_C.DATA.TEST_RATIO = 0.2
_C.DATA.SEED = 2026
_C.DATA.BATCH_SIZE = 1
_C.DATA.NUM_WORKERS = 4
_C.DATA.PIN_MEMORY = True

_C.PROMPT = CN()
_C.PROMPT.TYPE = "point"
_C.PROMPT.NUM_POINTS = -1
_C.PROMPT.SAMPLE_STRATEGY = "first"
_C.PROMPT.POINT_SOURCE = "fixation"
_C.PROMPT.BOX_SOURCE = "bbox"
_C.PROMPT.DURATION_FILTER = True
_C.PROMPT.FIXATION_TYPE_FILTER = "all"
_C.TRAIN = CN()
_C.TRAIN.EPOCHS = 1
_C.TRAIN.LR = 5e-6
_C.TRAIN.LR_BACKBONE_RATIO = 1e-5
_C.TRAIN.WEIGHT_DECAY = 1e-4
_C.TRAIN.LR_DROP_EPOCHS = [30]
_C.TRAIN.LR_DROP_FACTOR = 0.1
_C.TRAIN.CLIP_MAX_NORM = 0.1
_C.TRAIN.ACCUM_STEPS = 4
_C.TRAIN.LOG_INTERVAL = 10
_C.TRAIN.SAVE_INTERVAL = 1
_C.TRAIN.OUTPUT_DIR = "checkpoints/main"
_C.TRAIN.SEED = 2026
_C.TRAIN.AMP = True
_C.TRAIN.RESUME = ""

_C.LOSS = CN()
_C.LOSS.LOSS_CE = 2.0
_C.LOSS.LOSS_BBOX = 0.0
_C.LOSS.LOSS_GIOU = 0.0
_C.LOSS.LOSS_MASK = 0.0
_C.LOSS.LOSS_DICE = 0.0
_C.LOSS.PRESENCE_LOSS = 0.0

_C.MATCHER = CN()
_C.MATCHER.COST_CLASS = 2.0
_C.MATCHER.COST_BBOX = 5.0
_C.MATCHER.COST_GIOU = 2.0
_C.MATCHER.ALPHA = 0.25
_C.MATCHER.GAMMA = 2.0
_C.MATCHER.FOCAL = True

_C.TEST = CN()
_C.TEST.CONFIDENCE_THRESHOLD = 0.5
_C.TEST.OUTPUT_DIR = "outputs/prompt_ensemble"
_C.TEST.CHECKPOINT = ""
_C.TEST.VISUALIZE = False
_C.TEST.VIS_DIR = "outputs/vis"


def get_cfg_defaults() -> CN:
    return _C.clone()


def load_config(
    config_path: str | None = None,
    cli_overrides: list[str] | None = None,
) -> CN:
    cfg = get_cfg_defaults()
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            cfg.merge_from_file(str(path))
        else:
            print(f"[config] WARNING: config file not found at {config_path}; using defaults")
    if cli_overrides:
        cfg.merge_from_list(cli_overrides)
    cfg.PROMPT.DURATION_FILTER = True
    cfg.freeze()
    return cfg


__all__ = ["get_cfg_defaults", "load_config"]
