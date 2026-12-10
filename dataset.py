from __future__ import annotations

import csv
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T


class MedicalSegDataset(Dataset, ABC):


    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: int = 1008,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.image_size = image_size

        self.samples: list[tuple[Path, Path]] = []
        self._load_sample_list()


        self.image_transforms = T.Compose([
            T.ToImage(),
            T.ToDtype(torch.uint8, scale=True),
            T.Resize((image_size, image_size)),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])


    @abstractmethod
    def _load_sample_list(self) -> None:

        ...

    @abstractmethod
    def _load_annotations(self, index: int) -> dict:

        ...


    @staticmethod
    def _load_image_pil(path: Path):

        try:
            return Image.open(path).convert("RGB")
        except Exception:
            ext = path.suffix.lower()
            if ext in (".tif", ".tiff"):
                import tifffile as _tifffile
                import numpy as np
                arr = _tifffile.imread(str(path))
                if arr.ndim == 2:
                    arr = np.stack([arr, arr, arr], axis=-1)
                elif arr.shape[2] == 4:
                    arr = arr[:, :, :3]
                return Image.fromarray(arr, mode="RGB")
            raise


    def __getitem__(self, index: int) -> dict:
        img_path, mask_path = self.samples[index]


        image = self._load_image_pil(img_path)
        orig_w, orig_h = image.size
        image_tensor = self.image_transforms(image)


        if getattr(self, "_no_mask", False):
            mask_binary = np.zeros((orig_h, orig_w), dtype=np.uint8)
            mask_orig = torch.zeros(1, orig_h, orig_w)
        else:
            mask = self._load_image_pil(mask_path).convert("L")
            mask_np = np.array(mask)
            mask_binary = (mask_np > 127).astype(np.uint8)
            mask_orig = torch.from_numpy(mask_binary).unsqueeze(0).float()

        mask_resized = T.Resize(
            (self.image_size, self.image_size),
            interpolation=T.InterpolationMode.NEAREST,
        )(mask_orig)


        annotations = self._load_annotations(index)
        annotations["orig_size"] = (orig_h, orig_w)
        annotations["mask"] = mask_binary

        return {
            "image": image_tensor,
            "mask": mask_resized,
            "mask_orig": mask_orig,
            "orig_size": (orig_h, orig_w),
            "image_name": img_path.name,
            "annotations": annotations,
        }

    @abstractmethod
    def __len__(self) -> int:
        ...


class KvasirSEGDataset(MedicalSegDataset):


    _fixation_cache: dict[str, np.ndarray] | None = None

    def __init__(self, root: str, split: str = "train", image_size: int = 1008,
                 split_mode: str = "random",
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.0,
                 seed: int = 42,
                 no_bbox: bool = False,
                 no_mask: bool = False) -> None:
        self._split_mode = split_mode
        self._train_ratio = train_ratio
        self._val_ratio = val_ratio
        self._seed = seed
        self._no_bbox = no_bbox
        self._no_mask = no_mask
        self._preload_fixations(Path(root))
        super().__init__(root, split, image_size)


    def _load_sample_list(self) -> None:
        root = self.root

        if self._split_mode == "file":
            self._load_from_files(root)
        else:
            self._load_random_split(root)

    def _load_from_files(self, root: Path) -> None:

        if self.split == "train":
            list_file = root / "train_images.txt"
        elif self.split == "test":
            list_file = root / "test_images.txt"
        elif self.split == "val":

            return
        else:
            raise ValueError(f"Unknown split: {self.split}")

        if not list_file.exists():
            raise FileNotFoundError(
                f"[dataset] SPLIT_MODE=file but {list_file} not found.  "
                f"Expected train_images.txt and test_images.txt in {root}."
            )

        with open(list_file) as f:
            names = [line.strip() for line in f if line.strip()]

        for name in names:
            stem = Path(name).stem
            self.samples.append((
                root / "images" / f"{stem}.jpg",
                root / "masks"  / f"{stem}.jpg",
            ))

    def _load_random_split(self, root: Path) -> None:

        all_images = sorted((root / "images").glob("*.jpg"))
        all_names = [p.stem for p in all_images]

        rng = np.random.RandomState(self._seed)
        indices = np.arange(len(all_names))
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(n * self._train_ratio)
        n_val = int(n * self._val_ratio)

        if self.split == "train":
            sel = indices[:n_train]
        elif self.split == "val":
            if n_val == 0:
                return
            sel = indices[n_train : n_train + n_val]
        elif self.split == "test":
            sel = indices[n_train + n_val :]
        else:
            raise ValueError(f"Unknown split: {self.split}")

        for idx in sel:
            name = all_names[idx]
            self.samples.append((
                root / "images" / f"{name}.jpg",
                root / "masks"  / f"{name}.jpg",
            ))


    @classmethod
    def _preload_fixations(cls, root: Path) -> None:

        if cls._fixation_cache is not None:
            return
        gaze_path = root / "gaze_annotation" / "kvasir_fixation.csv"
        cache: dict[str, list[tuple[float, float, float]]] = {}
        if gaze_path.exists():
            with open(gaze_path, newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    img_name = row[0]
                    x, y = float(row[2]), float(row[3])
                    dur = float(row[4]) if len(row) > 4 else 0.0
                    cache.setdefault(img_name, []).append((x, y, dur))
        cls._fixation_cache = {
            k: np.array(v, dtype=np.float32) for k, v in cache.items()
        }


    def _load_annotations(self, index: int) -> dict:
        img_name = self.samples[index][0].name
        root = self.root


        bbox: np.ndarray | None = None
        if not self._no_bbox:
            bbox_csv = root / "bbox" / f"{Path(img_name).stem}.csv"
            if bbox_csv.exists():
                with open(bbox_csv, newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        bbox = np.array([
                            float(row["xmin"]), float(row["ymin"]),
                            float(row["xmax"]), float(row["ymax"]),
                        ], dtype=np.float32)
                        break


        fixations = None
        if self._fixation_cache is not None:
            fixations = self._fixation_cache.get(img_name)

        return {"bbox": bbox, "fixations": fixations}

    def __len__(self) -> int:
        return len(self.samples)


class GazeFixationDataset(MedicalSegDataset):


    _csv_prefix: str = ""
    _img_extensions: tuple[str, ...] = (".png", ".jpg", ".tif")
    _fixation_cache: dict[str, np.ndarray] | None = None

    def __init__(self, root: str, split: str = "train", image_size: int = 1008,
                 split_mode: str = "random",
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.0,
                 seed: int = 42,
                 no_bbox: bool = False,
                 no_mask: bool = False) -> None:
        self._split_mode = split_mode
        self._train_ratio = train_ratio
        self._val_ratio = val_ratio
        self._seed = seed
        self._no_bbox = no_bbox
        self._no_mask = no_mask
        self._preload_fixations(Path(root))
        super().__init__(root, split, image_size)


    @classmethod
    def _img_exts(cls) -> tuple[str, ...]:

        return cls._img_extensions


    _TYPE_MAP: dict[str, int] = {
        "saccade": 0,
        "fixation": 1,
        "unclassified": 2,
    }

    @classmethod
    def _parse_fixation_type(cls, type_str: str) -> int:

        return cls._TYPE_MAP.get(type_str.strip().lower(), -1)

    @classmethod
    def _preload_fixations(cls, root: Path) -> None:


        if cls._fixation_cache is not None:
            return
        gaze_path = root / "gaze.csv"
        cache: dict[str, list[tuple[float, float, float, int]]] = {}
        if gaze_path.exists():
            with open(gaze_path, newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if not row:
                        continue

                    full_name = row[0].strip()
                    stem = cls._extract_stem(full_name)
                    if stem is None:
                        continue
                    x = float(row[2])
                    y = float(row[3])
                    dur = float(row[4]) if len(row) > 4 else 0.0
                    type_code = cls._parse_fixation_type(row[5]) if len(row) > 5 else -1
                    cache.setdefault(stem, []).append((x, y, dur, type_code))
        cls._fixation_cache = {
            k: np.array(v, dtype=np.float32) for k, v in cache.items()
        }

    @classmethod
    def _extract_stem(cls, csv_name: str) -> str | None:

        prefix = cls._csv_prefix

        marker = prefix + "-"
        if csv_name.startswith(marker):
            filename = csv_name[len(marker):]
        else:

            parts = csv_name.split("-", 1)
            filename = parts[1] if len(parts) > 1 else csv_name
        return Path(filename).stem


    def _load_sample_list(self) -> None:
        root = self.root
        if self._split_mode == "file":
            self._load_from_files(root)
        else:
            self._load_random_split(root)

    def _load_from_files(self, root: Path) -> None:

        if self.split == "train":
            list_file = root / "train_images.txt"
        elif self.split == "test":
            list_file = root / "test_images.txt"
        elif self.split == "val":
            return
        else:
            raise ValueError(f"Unknown split: {self.split}")

        if list_file.exists():
            with open(list_file) as f:
                names = [line.strip() for line in f if line.strip()]
            for name in names:
                stem = Path(name).stem
                self._add_sample_by_stem(root, stem)
        else:

            self._add_all_images(root)

    def _load_random_split(self, root: Path) -> None:

        all_stems = sorted(self._list_image_stems(root))
        rng = np.random.RandomState(self._seed)
        indices = np.arange(len(all_stems))
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(n * self._train_ratio)
        n_val = int(n * self._val_ratio)

        if self.split == "train":
            sel = indices[:n_train]
        elif self.split == "val":
            if n_val == 0:
                return
            sel = indices[n_train : n_train + n_val]
        elif self.split == "test":
            sel = indices[n_train + n_val :]
        else:
            raise ValueError(f"Unknown split: {self.split}")

        for idx in sel:
            stem = all_stems[idx]
            self._add_sample_by_stem(root, stem)


    @classmethod
    def _list_image_stems(cls, root: Path) -> list[str]:

        stems: set[str] = set()
        for ext in cls._img_exts():
            for p in (root / "images").glob(f"*{ext}"):
                stems.add(p.stem)
        return sorted(stems)

    def _add_sample_by_stem(self, root: Path, stem: str) -> None:

        img_path = self._find_file(root / "images", stem)
        mask_path = self._find_file(root / "masks", stem)
        if img_path is not None and mask_path is not None:
            self.samples.append((img_path, mask_path))

    @classmethod
    def _find_file(cls, directory: Path, stem: str) -> Path | None:

        for ext in cls._img_exts():
            candidate = directory / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _add_all_images(self, root: Path) -> None:

        for stem in self._list_image_stems(root):
            self._add_sample_by_stem(root, stem)


    def _load_annotations(self, index: int) -> dict:
        img_stem = self.samples[index][0].stem


        bbox = None


        fixations = None
        if self._fixation_cache is not None:
            fixations = self._fixation_cache.get(img_stem)

        return {"bbox": bbox, "fixations": fixations}

    def __len__(self) -> int:
        return len(self.samples)


class CVC300Dataset(GazeFixationDataset):


    _csv_prefix: str = "CVC300"
    _img_extensions: tuple[str, ...] = (".png",)
    _fixation_cache: dict[str, np.ndarray] | None = None


class CVCClinicDBDataset(GazeFixationDataset):


    _csv_prefix: str = "CVCClinicDB"
    _img_extensions: tuple[str, ...] = (".tif", ".tiff", ".png")
    _fixation_cache: dict[str, np.ndarray] | None = None


class CVCColonDBDataset(GazeFixationDataset):


    _csv_prefix: str = "CVCColonDB"
    _img_extensions: tuple[str, ...] = (".png",)
    _fixation_cache: dict[str, np.ndarray] | None = None


class ETISDataset(GazeFixationDataset):


    _csv_prefix: str = "ETIS"
    _img_extensions: tuple[str, ...] = (".png",)
    _fixation_cache: dict[str, np.ndarray] | None = None


_DATASET_REGISTRY: dict[str, type] = {
    "Kvasir-SEG": KvasirSEGDataset,
    "CVC-300": CVC300Dataset,
    "CVC-ClinicDB": CVCClinicDBDataset,
    "CVC-ColonDB": CVCColonDBDataset,
    "ETIS": ETISDataset,
}


def get_dataset_cls(data_root: str) -> type:

    p = str(Path(data_root).resolve())
    for key, cls in _DATASET_REGISTRY.items():
        if key in p:
            return cls

    return KvasirSEGDataset


_POLYP_DATASETS_BASE = Path(__file__).resolve().parent.parent / "datasets"

_POLYP_DATASET_ROOTS: dict[str, Path] = {
    "Kvasir-SEG":     _POLYP_DATASETS_BASE / "Kvasir-SEG",
    "CVC-300":        _POLYP_DATASETS_BASE / "CVC-300",
    "CVC-ClinicDB":   _POLYP_DATASETS_BASE / "CVC-ClinicDB",
    "CVC-ColonDB":    _POLYP_DATASETS_BASE / "CVC-ColonDB",
    "ETIS":           _POLYP_DATASETS_BASE / "ETIS",
}


_POLYP_TRAIN_SOURCES = ["Kvasir-SEG", "CVC-ClinicDB"]


_POLYP_TEST_SOURCES = ["Kvasir-SEG", "CVC-300", "CVC-ClinicDB", "CVC-ColonDB", "ETIS"]


class PraNetConcatDataset(Dataset):


    def __init__(self, datasets: list[MedicalSegDataset]) -> None:
        super().__init__()
        self._datasets = datasets
        self._limits: list[int] = []
        total = 0
        for ds in datasets:
            total += len(ds)
            self._limits.append(total)

    def __len__(self) -> int:
        return self._limits[-1] if self._limits else 0

    def __getitem__(self, index: int) -> dict:

        for i, limit in enumerate(self._limits):
            if index < limit:
                ds_idx = index if i == 0 else index - self._limits[i - 1]
                return self._datasets[i][ds_idx]
        raise IndexError(f"Index {index} out of range for dataset of size {len(self)}")

    @property
    def datasets(self) -> list[MedicalSegDataset]:
        return self._datasets


def build_praNet_train_dataset(image_size: int = 1008, **kwargs) -> PraNetConcatDataset:

    datasets: list[MedicalSegDataset] = []
    for name in _POLYP_TRAIN_SOURCES:
        root = str(_POLYP_DATASET_ROOTS[name])
        cls = _DATASET_REGISTRY[name]
        ds = cls(root=root, split="train", image_size=image_size, **kwargs)
        datasets.append(ds)
    logging.info("[PraNet] Train dataset: %s → %d samples",
                 " + ".join(_POLYP_TRAIN_SOURCES), sum(len(d) for d in datasets))
    return PraNetConcatDataset(datasets)


def build_praNet_test_dataset(dataset_name: str, image_size: int = 1008,
                              **kwargs) -> MedicalSegDataset:

    if dataset_name not in _POLYP_DATASET_ROOTS:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}.  "
            f"Choose from: {_POLYP_TEST_SOURCES!r}"
        )
    root = str(_POLYP_DATASET_ROOTS[dataset_name])
    cls = _DATASET_REGISTRY[dataset_name]
    ds = cls(root=root, split="test", image_size=image_size, **kwargs)
    logging.info("[PraNet] Test dataset %s: %d samples", dataset_name, len(ds))
    return ds


def get_praNet_dataset_root(dataset_name: str) -> Path:

    if dataset_name not in _POLYP_DATASET_ROOTS:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")
    return _POLYP_DATASET_ROOTS[dataset_name]


def list_praNet_test_sources() -> list[str]:

    return list(_POLYP_TEST_SOURCES)


def list_registered_datasets() -> list[str]:

    return list(_DATASET_REGISTRY)


_ORIG_BUILTINS_OPEN = None
_ORIG_PIL_OPEN = None
_BBOX_LEAK_CHECK_ACTIVE: bool = False
_TEST_SPLIT_GUARD_ACTIVE: bool = False
_MASK_LEAK_GUARD_DIR: str | None = None


_OPEN_GUARD_DIRS: list[str] = []
_OPEN_GUARD_PATHS: list[str] = []


def _install_open_guard() -> None:

    global _ORIG_BUILTINS_OPEN
    if _ORIG_BUILTINS_OPEN is not None:
        return
    import builtins
    _ORIG_BUILTINS_OPEN = builtins.open

    def _guarded_open(file, *args, **kwargs):
        p = str(Path(file).resolve())
        for d in _OPEN_GUARD_DIRS:
            if p.startswith(d):
                raise RuntimeError(
                    f"[data leak] Forbidden file opened: {file}.  "
                    f"Path matches guarded directory {d}."
                )
        for fp in _OPEN_GUARD_PATHS:
            if p == fp:
                raise RuntimeError(
                    f"[data leak] Forbidden file opened: {file}.  "
                    f"Path matches guarded file {fp}."
                )
        return _ORIG_BUILTINS_OPEN(file, *args, **kwargs)

    builtins.open = _guarded_open


def _uninstall_open_guard() -> None:

    global _ORIG_BUILTINS_OPEN
    if _ORIG_BUILTINS_OPEN is not None:
        import builtins
        builtins.open = _ORIG_BUILTINS_OPEN
        _ORIG_BUILTINS_OPEN = None


def enable_bbox_leak_check(data_root: str) -> None:

    global _BBOX_LEAK_CHECK_ACTIVE
    _BBOX_LEAK_CHECK_ACTIVE = True
    guard_dir = str(Path(data_root).resolve() / "bbox")
    if guard_dir not in _OPEN_GUARD_DIRS:
        _OPEN_GUARD_DIRS.append(guard_dir)
    _install_open_guard()
    logging.info("[guard] bbox-leak-check ENABLED (guarding %s).", guard_dir)


def disable_bbox_leak_check() -> None:

    global _BBOX_LEAK_CHECK_ACTIVE
    _BBOX_LEAK_CHECK_ACTIVE = False


    if not _BBOX_LEAK_CHECK_ACTIVE and not _TEST_SPLIT_GUARD_ACTIVE:
        _OPEN_GUARD_DIRS.clear()
        _OPEN_GUARD_PATHS.clear()
        _uninstall_open_guard()
        logging.info("[guard] all open-guards DISABLED.")


_ORIG_DATASET_INITS: dict[type, object] = {}


def enable_test_split_guard() -> None:

    global _TEST_SPLIT_GUARD_ACTIVE
    if _TEST_SPLIT_GUARD_ACTIVE:
        return
    _TEST_SPLIT_GUARD_ACTIVE = True

    for _ds_name, ds_cls in _DATASET_REGISTRY.items():
        _orig_init = ds_cls.__init__

        def _make_guarded_init(orig_init, cls_name):
            def _guarded_init(self, root, split="train", image_size=1008,
                              split_mode="random", train_ratio=0.8, val_ratio=0.0,
                              seed=42, no_bbox=False, no_mask=False):
                if split == "test":
                    raise RuntimeError(
                        f"[test leak] {cls_name}(split='test') constructed "
                        f"while test-split-guard is active.  "
                        f"Training must never access test data."
                    )
                orig_init(self, root, split=split, image_size=image_size,
                          split_mode=split_mode, train_ratio=train_ratio,
                          val_ratio=val_ratio, seed=seed,
                          no_bbox=no_bbox, no_mask=no_mask)
            return _guarded_init

        _ORIG_DATASET_INITS[ds_cls] = _orig_init
        ds_cls.__init__ = _make_guarded_init(_orig_init, _ds_name)

    logging.info("[guard] test-split-guard ENABLED (%d dataset classes).",
                 len(_DATASET_REGISTRY))


def disable_test_split_guard() -> None:

    global _TEST_SPLIT_GUARD_ACTIVE
    if not _TEST_SPLIT_GUARD_ACTIVE:
        return
    _TEST_SPLIT_GUARD_ACTIVE = False
    for ds_cls, orig_init in _ORIG_DATASET_INITS.items():
        ds_cls.__init__ = orig_init
    _ORIG_DATASET_INITS.clear()
    logging.info("[guard] test-split-guard DISABLED.")


def enable_mask_leak_check(data_root: str) -> None:

    global _ORIG_PIL_OPEN, _MASK_LEAK_GUARD_DIR
    if _ORIG_PIL_OPEN is not None:
        return
    _ORIG_PIL_OPEN = Image.open
    _MASK_LEAK_GUARD_DIR = str(Path(data_root).resolve() / "masks")

    def _guarded_open(fp, *args, **kwargs):
        p = str(Path(fp).resolve())
        if p.startswith(_MASK_LEAK_GUARD_DIR):
            raise RuntimeError(
                f"[mask leak] GT mask file opened: {fp}.  "
                f"Mask files under {_MASK_LEAK_GUARD_DIR} are forbidden."
            )
        return _ORIG_PIL_OPEN(fp, *args, **kwargs)

    Image.open = _guarded_open
    logging.info("[guard] mask-leak-check ENABLED (guarding %s).", _MASK_LEAK_GUARD_DIR)


def disable_mask_leak_check() -> None:

    global _ORIG_PIL_OPEN, _MASK_LEAK_GUARD_DIR
    if _ORIG_PIL_OPEN is not None:
        Image.open = _ORIG_PIL_OPEN
        _ORIG_PIL_OPEN = None
        _MASK_LEAK_GUARD_DIR = None
        logging.info("[guard] mask-leak-check DISABLED.")
