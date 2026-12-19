"""Hardware detection, language specs, and training hyperparameters."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "training" / "checkpoints"
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class LanguageDatasetSpec:
    code: str
    aksharantar_code: str
    name: str
    native_name: str
    script: str
    unicode_start: int
    unicode_end: int
    sample_inputs: tuple[str, ...]

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/{self.aksharantar_code}.zip"


# All 9 languages present in backend/app/services/language_registry.py
MULTILINGUAL_SPECS: tuple[LanguageDatasetSpec, ...] = (
    LanguageDatasetSpec("ta", "tam", "Tamil", "தமிழ்", "Tamil", 0x0B80, 0x0BFF, ("vanakkam", "nandri", "amma", "chennai")),
    LanguageDatasetSpec("hi", "hin", "Hindi", "हिन्दी", "Devanagari", 0x0900, 0x097F, ("namaste", "bharat", "pyar", "dhanyavad")),
    LanguageDatasetSpec("te", "tel", "Telugu", "తెలుగు", "Telugu", 0x0C00, 0x0C7F, ("namaskaram", "telugu", "hyderabad", "dhanyavadamulu")),
    LanguageDatasetSpec("ml", "mal", "Malayalam", "മലയാളം", "Malayalam", 0x0D00, 0x0D7F, ("namaskaram", "malayalam", "keralam", "nanni")),
    LanguageDatasetSpec("kn", "kan", "Kannada", "ಕನ್ನಡ", "Kannada", 0x0C80, 0x0CFF, ("namaskara", "kannada", "bengaluru", "dhanyavadagalu")),
    LanguageDatasetSpec("bn", "ben", "Bengali", "বাংলা", "Bengali", 0x0980, 0x09FF, ("nomoskar", "bangla", "kolkata", "dhonnobad")),
    LanguageDatasetSpec("gu", "guj", "Gujarati", "ગુજરાતી", "Gujarati", 0x0A80, 0x0AFF, ("namaste", "gujarat", "bharat", "aabhar")),
    LanguageDatasetSpec("mr", "mar", "Marathi", "मराठी", "Devanagari", 0x0900, 0x097F, ("namaskar", "marathi", "pune", "dhanyavad")),
    LanguageDatasetSpec("pa", "pan", "Punjabi", "ਪੰਜਾਬੀ", "Gurmukhi", 0x0A00, 0x0A7F, ("sat", "punjab", "amritsar", "shukriya")),
)


def is_in_script(ch: str, spec: LanguageDatasetSpec) -> bool:
    code = ord(ch)
    return spec.unicode_start <= code <= spec.unicode_end


def detect_hardware() -> dict[str, Any]:
    """Inspect local OS, CPU, RAM, disk, GPU, CUDA, and PyTorch settings."""
    cpu_count = os.cpu_count() or 1
    disk = shutil.disk_usage(PROJECT_ROOT)
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    gpu_mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_available
        else None
    )

    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_processor": platform.processor(),
        "cpu_cores": cpu_count,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_mem_gb,
        "device": "cuda" if cuda_available else "cpu",
    }

    # Try fetching system RAM on Windows without extra packages
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            info["ram_total_gb"] = round(mem.ullTotalPhys / (1024**3), 2)
            info["ram_free_gb"] = round(mem.ullAvailPhys / (1024**3), 2)
    except Exception:
        pass

    return info


@dataclass
class TrainingConfig:
    d_model: int = 128
    n_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    max_seq_len: int = 64
    batch_size: int = 128
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    num_epochs: int = 12
    early_stop_patience: int = 4
    max_train_per_lang: int = 20000
    max_valid_per_lang: int = 1000
    max_test_per_lang: int = 1000
    eval_samples_per_lang: int = 300
    num_workers: int = 0
    use_amp: bool = False
    seed: int = 42
    device: str = "cpu"
    model_version: str = "2.0.0-multilingual"
    keep_raw_zips: bool = False  # Protect limited disk space by removing raw ZIP after verified preprocessing

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_auto_config(hw: dict[str, Any]) -> TrainingConfig:
    """Select optimal hyperparameters based on detected local hardware."""
    if hw["cuda_available"]:
        vram = hw.get("gpu_vram_gb") or 4.0
        batch = 256 if vram >= 6.0 else 128
        return TrainingConfig(
            d_model=128,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            dropout=0.1,
            max_seq_len=64,
            batch_size=batch,
            learning_rate=5e-4,
            num_epochs=15,
            max_train_per_lang=60000,
            max_valid_per_lang=2000,
            max_test_per_lang=2000,
            eval_samples_per_lang=500,
            num_workers=0,  # Safe on Windows spawn
            use_amp=True,
            device="cuda",
        )

    # CPU-optimized configuration for fast, genuine convergence across all 9 languages
    free_gb = hw.get("disk_free_gb") or 5.0
    cpu_cores = hw.get("cpu_cores") or 4
    torch.set_num_threads(max(1, min(cpu_cores, 8)))
    return TrainingConfig(
        d_model=128,
        n_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        d_ff=512,
        dropout=0.1,
        max_seq_len=64,
        batch_size=128,
        learning_rate=8e-4,
        num_epochs=12,
        early_stop_patience=4,
        max_train_per_lang=15000,
        max_valid_per_lang=800,
        max_test_per_lang=800,
        eval_samples_per_lang=250,
        num_workers=0,
        use_amp=False,
        device="cpu",
        keep_raw_zips=(free_gb > 15.0),
    )


def print_hardware_report(hw: dict[str, Any], cfg: TrainingConfig) -> None:
    print("=" * 68)
    print("TRANSLITAI — LOCAL HARDWARE COMPATIBILITY REPORT")
    print("=" * 68)
    print(f"OS             : {hw['os']}")
    print(f"Python         : {hw['python']}")
    print(f"CPU            : {hw['cpu_processor']} ({hw['cpu_cores']} logical cores)")
    if "ram_total_gb" in hw:
        print(f"RAM            : {hw['ram_free_gb']:.2f} GB free / {hw['ram_total_gb']:.2f} GB total")
    print(f"Disk Free      : {hw['disk_free_gb']:.2f} GB / {hw['disk_total_gb']:.2f} GB")
    print(f"PyTorch        : {hw['torch_version']}")
    print(f"CUDA Available : {hw['cuda_available']}")
    if hw["cuda_available"]:
        print(f"GPU            : {hw['gpu_name']} ({hw['gpu_vram_gb']} GB VRAM)")
    print("-" * 68)
    print(f"Selected Device: {cfg.device.upper()} (AMP={cfg.use_amp}, threads={torch.get_num_threads()})")
    print(f"Model Config   : d_model={cfg.d_model}, heads={cfg.n_heads}, enc={cfg.num_encoder_layers}, dec={cfg.num_decoder_layers}, d_ff={cfg.d_ff}, max_len={cfg.max_seq_len}")
    print(f"Training Budget: {cfg.max_train_per_lang:,} train/lang | batch={cfg.batch_size} | lr={cfg.learning_rate} | epochs={cfg.num_epochs}")
    print(f"Disk Policy    : keep_raw_zips={cfg.keep_raw_zips} (streams directly inside ZIP to save space)")
    print("=" * 68)
