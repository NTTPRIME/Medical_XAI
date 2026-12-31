import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
OUTPUTS_DIR = ROOT_DIR / "outputs"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

IMPORT_WARNING = ""
try:
    from models import SUPPORTED_MODELS  # noqa: E402
except Exception as exc:
    SUPPORTED_MODELS = [
        "resnet50",
        "densenet121",
        "efficientnet_b0",
        "swin_tiny_patch4_window7_224",
        "vit_base_patch16_224",
    ]
    IMPORT_WARNING = f"⚠️ Không import được src/models.py ({exc}), đang dùng danh sách mặc định.\n"

STAGES = ["data", "train", "eval", "xai", "all"]


class PipelineGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Medical_XAI_ECG - Pipeline Controller")
        self.root.geometry("860x610")
        self.process = None
        self.active_save_tag = ""

        self._build_ui()
        if IMPORT_WARNING:
            self.append_log(IMPORT_WARNING)

    def _build_ui(self) -> None:
        ctrl = ttk.LabelFrame(self.root, text="Cấu hình chạy pipeline", padding=10)
        ctrl.pack(fill="x", padx=10, pady=8)

        # Khung riêng cho lưới nhập liệu (tách khỏi dòng RUN_TAG để không bị kéo giãn)
        form_frame = ttk.Frame(ctrl)
        form_frame.pack(fill="x")

        # Hàng 1: Stage, Model, Seed
        ttk.Label(form_frame, text="Stage:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.stage_var = tk.StringVar(value="data")
        self.stage_cb = ttk.Combobox(
            form_frame, textvariable=self.stage_var, values=STAGES, state="readonly", width=12
        )
        self.stage_cb.grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(form_frame, text="Model:").grid(row=0, column=2, sticky="w", padx=8, pady=4)
        self.model_var = tk.StringVar(value="resnet50")
        self.model_cb = ttk.Combobox(
            form_frame, textvariable=self.model_var, values=SUPPORTED_MODELS, state="readonly", width=30
        )
        self.model_cb.grid(row=0, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(form_frame, text="Seed:").grid(row=0, column=4, sticky="w", padx=8, pady=4)
        self.seed_var = tk.StringVar(value="42")
        self.seed_entry = ttk.Entry(form_frame, textvariable=self.seed_var, width=8)
        self.seed_entry.grid(row=0, column=5, sticky="w", padx=4, pady=4)

        # Hàng 2: Tùy chọn -B và --crop
        self.no_pyc_var = tk.BooleanVar(value=True)
        self.no_pyc_cb = ttk.Checkbutton(
            form_frame, text="Dùng cờ -B (không sinh __pycache__)", variable=self.no_pyc_var
        )
        self.no_pyc_cb.grid(row=1, column=0, columnspan=3, sticky="w", padx=4, pady=4)

        self.crop_var = tk.BooleanVar(value=True)
        self.crop_cb = ttk.Checkbutton(
            form_frame, text="Cắt header/footer (--crop)", variable=self.crop_var
        )
        self.crop_cb.grid(row=1, column=3, columnspan=3, sticky="w", padx=8, pady=4)

        # Dòng RUN_TAG, SAVE_TAG & cảnh báo tách riêng bằng .pack()
        self.tag_preview_var = tk.StringVar()
        self.tag_label = tk.Label(
            ctrl,
            textvariable=self.tag_preview_var,
            anchor="w",
            justify="left",
            wraplength=800,
            font=("Consolas", 9, "bold"),
        )
        self.tag_label.pack(fill="x", padx=4, pady=(6, 0))

        for var in (self.stage_var, self.model_var, self.seed_var, self.crop_var):
            var.trace_add("write", lambda *_: self._update_run_tag_preview())
        self._update_run_tag_preview()

        # Hàng 3: Nút điều khiển
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=10, pady=4)

        self.run_btn = ttk.Button(btn_frame, text="▶ Chạy Pipeline", command=self.start_pipeline)
        self.run_btn.pack(side="left", padx=4)

        self.stop_btn = ttk.Button(btn_frame, text="■ Dừng", command=self.stop_pipeline, state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        ttk.Button(btn_frame, text="📂 Mở thư mục outputs/", command=self.open_outputs).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="🗑 Xóa log", command=self.clear_log).pack(side="right", padx=4)

        # Khu vực hiển thị log trực tiếp
        log_frame = ttk.LabelFrame(self.root, text="Log thực thi trực tiếp", padding=8)
        log_frame.pack(fill="both", expand=True, padx=10, pady=8)

        self.log_box = scrolledtext.ScrolledText(log_frame, wrap="word", font=("Consolas", 10), state="disabled")
        self.log_box.pack(fill="both", expand=True)

    def _get_validated_seed(self) -> int:
        seed = int(self.seed_var.get().strip())
        if seed <= 0:
            raise ValueError("Seed phải > 0")
        return seed

    def _build_run_tag(self, seed: int) -> str:
        mode = "crop" if self.crop_var.get() else "raw"
        return f"{self.model_var.get()}_{mode}_seed{seed}"

    def _describe_storage_target(self, stage: str, run_tag: str, ckpt_exists: bool):
        model_name = self.model_var.get()
        if stage == "data":
            return (
                f"check_only::{run_tag}",
                "không ghi file kết quả (chỉ kiểm tra dữ liệu & forward pass)",
                False,
            )
        if stage == "xai" and not ckpt_exists:
            return (
                f"smoke_untrained::{run_tag}",
                f"outputs/{{metrics,figures}}/smoke_untrained/{model_name}/",
                True,
            )
        if stage == "train":
            return (
                f"trained::{run_tag}",
                "outputs/{checkpoints,metrics}/",
                False,
            )
        if stage == "all":
            return (
                f"trained::{run_tag}",
                "outputs/{checkpoints,metrics,figures}/",
                False,
            )
        return (
            f"trained::{run_tag}",
            "outputs/{metrics,figures}/",
            False,
        )

    def _set_controls_locked(self, locked: bool) -> None:
        if locked:
            self.stage_cb.configure(state="disabled")
            self.model_cb.configure(state="disabled")
            self.seed_entry.configure(state="disabled")
            self.no_pyc_cb.configure(state="disabled")
            self.crop_cb.configure(state="disabled")
        else:
            self.stage_cb.configure(state="readonly")
            self.model_cb.configure(state="readonly")
            self.seed_entry.configure(state="normal")
            self.no_pyc_cb.configure(state="normal")
            self.crop_cb.configure(state="normal")

    def _update_run_tag_preview(self) -> None:
        try:
            seed = self._get_validated_seed()
        except ValueError:
            self.tag_preview_var.set("RUN_TAG: [Không hợp lệ - Seed phải là số nguyên dương > 0]")
            self.tag_label.configure(fg="#b00020")
            return

        run_tag = self._build_run_tag(seed)
        ckpt_file = OUTPUTS_DIR / "checkpoints" / f"{run_tag}_best.pth"
        stage = self.stage_var.get()
        save_tag, target_dir, is_smoke = self._describe_storage_target(stage, run_tag, ckpt_file.exists())

        if stage == "data":
            self.tag_preview_var.set(
                f"RUN_TAG: {run_tag}  |  SAVE_TAG: {save_tag}  ->  {target_dir}"
            )
            self.tag_label.configure(fg="#1565c0")
        elif is_smoke:
            self.tag_preview_var.set(
                f"RUN_TAG: {run_tag}  |  ⚠️ Thiếu {ckpt_file.name}\n"
                f"SAVE_TAG (cần xác nhận): {save_tag}  ->  {target_dir}"
            )
            self.tag_label.configure(fg="#b26a00")
        elif stage == "eval" and not ckpt_file.exists():
            self.tag_preview_var.set(
                f"RUN_TAG: {run_tag}  |  ⚠️ Thiếu {ckpt_file.name} (đang khóa — cần chạy train trước khi eval)"
            )
            self.tag_label.configure(fg="#b00020")
        else:
            self.tag_preview_var.set(
                f"RUN_TAG: {run_tag}  |  SAVE_TAG: {save_tag}  ->  {target_dir}"
            )
            self.tag_label.configure(fg="#1b5e20")

    def append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def open_outputs(self) -> None:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(str(OUTPUTS_DIR))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(OUTPUTS_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(OUTPUTS_DIR)])

    def start_pipeline(self) -> None:
        if self.process is not None:
            return

        try:
            seed = self._get_validated_seed()
        except ValueError:
            messagebox.showerror("Lỗi tham số", "Seed phải là số nguyên dương (> 0), ví dụ: 42.")
            return

        stage = self.stage_var.get()
        run_tag = self._build_run_tag(seed)
        ckpt_file = OUTPUTS_DIR / "checkpoints" / f"{run_tag}_best.pth"
        save_tag, target_dir, is_smoke = self._describe_storage_target(stage, run_tag, ckpt_file.exists())

        if stage == "eval" and not ckpt_file.exists():
            messagebox.showerror(
                "Thiếu checkpoint huấn luyện",
                f"Không tìm thấy checkpoint:\n{ckpt_file}\n\n"
                "Hãy chạy stage 'train' cho đúng cấu hình này trước khi chạy 'eval'.",
            )
            self.append_log(
                f"\n⛔ Đã chặn eval: thiếu checkpoint '{ckpt_file.name}' (RUN_TAG={run_tag}).\n"
            )
            return

        if is_smoke:
            confirmed = messagebox.askyesno(
                "Xác nhận chạy XAI smoke_untrained",
                f"⚠️ CẢNH BÁO: Không tìm thấy checkpoint '{ckpt_file.name}'.\n\n"
                f"Nếu tiếp tục, XAI sẽ chạy với trọng số khởi tạo ngẫu nhiên (untrained_init):\n"
                f"• SAVE_TAG khóa: {save_tag}\n"
                f"• Thư mục cô lập: {target_dir}\n\n"
                "Lưu ý: Đây chỉ là đối chứng âm tính, KHÔNG được dùng vào bảng kết quả huấn luyện.\n"
                "Bạn có chắc chắn muốn tiếp tục không?",
                icon="warning",
            )
            if not confirmed:
                self.append_log(
                    f"\n[Đã hủy] Người dùng không xác nhận chạy smoke_untrained cho '{run_tag}'.\n"
                )
                return

        cmd = [sys.executable, "-u"]
        if self.no_pyc_var.get():
            cmd.append("-B")
        cmd.extend([
            str(SRC_DIR / "main.py"),
            "--stage", stage,
            "--model", self.model_var.get(),
            "--seed", str(seed),
            "--crop" if self.crop_var.get() else "--no-crop",
        ])
        if is_smoke:
            cmd.append("--allow-smoke-untrained")

        self.active_save_tag = save_tag
        self.append_log(f"\n[RUN_TAG]: {run_tag}\n")
        self.append_log(f"[SAVE_TAG LOCKED]: {save_tag} -> {target_dir}\n")
        if is_smoke:
            self.append_log(
                f"⚠️ CẢNH BÁO: Thiếu checkpoint '{ckpt_file.name}' -> đã xác nhận lưu cô lập vào smoke_untrained/!\n"
            )
        self.append_log(f"$ {' '.join(cmd)}\n" + "-" * 60 + "\n")

        self._set_controls_locked(True)
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        threading.Thread(target=self._run_subprocess, args=(cmd,), daemon=True).start()

    def _run_subprocess(self, cmd) -> None:
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            self.process = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.root.after(0, self.append_log, line)
            code = self.process.wait()
            self.root.after(
                0,
                self.append_log,
                f"\n[Hoàn tất {self.active_save_tag} với mã thoát: {code}]\n",
            )
        except Exception as exc:
            self.root.after(0, self.append_log, f"\n[Lỗi khởi chạy]: {exc}\n")
        finally:
            self.process = None
            self.root.after(0, self._reset_buttons)

    def stop_pipeline(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.append_log(f"\n[Đã gửi lệnh dừng tiến trình: {self.active_save_tag}]\n")

    def _reset_buttons(self) -> None:
        self._set_controls_locked(False)
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._update_run_tag_preview()


def main() -> None:
    root = tk.Tk()
    PipelineGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()