"""Read-only viewer for saved lap runs. No dependency on the lap solver."""
import io
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np


RESULTS = Path(__file__).resolve().parent / "lap_results"
STATUS = {"running": "尚未結束", "complete": "已完圈", "timeout": "超時",
          "off_track": "駛出賽道", "failed": "計算失敗", "interrupted": "中斷"}
COLORS = ("#007f78", "#db6227", "#406dc2", "#923a85")
WHEELS = ("FL", "FR", "RL", "RR")
GROUPS = {
    "駕駛與車速": [
        ("車速 (km/h)", {"speed_kmh": "實際", "target_kmh": "目標"}),
        ("前輪轉角 (°)", {"steer_deg": "轉角"}),
        ("單馬達扭矩指令 (Nm)", {"command_nm": "驅動 / 制動"}),
    ],
    "路徑與車身": [
        ("中心線偏差 (m)", {"error_m": "左正右負"}),
        ("車身姿態 (°)", {"roll_deg": "側傾", "pitch_deg": "俯仰"}),
        ("偏航角速度 (rad/s)", {"yaw_rate_rad_s": "偏航"}),
    ],
    "四輪懸吊": [
        ("輪胎垂直力 (N)", {f"fz_{w}_N": w for w in WHEELS}),
        ("輪端行程 (mm)", {f"travel_{w}_mm": w for w in WHEELS}),
    ],
}


def read_run(folder):
    info = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    if info.get("reason") and not (folder/"telemetry.csv").exists():
        raise ValueError(info["reason"])
    center = np.loadtxt(folder/"centerline.csv", delimiter=",", skiprows=1, ndmin=2)
    # A writer may still be appending a row. Only consume complete lines.
    raw = (folder/"telemetry.csv").read_bytes().rpartition(b"\n")[0]
    if b"\n" not in raw:
        raise ValueError("尚無完整資料列")
    data = np.genfromtxt(io.BytesIO(raw), delimiter=",", names=True, ndmin=1)
    required = {"time_s", "distance_m", "x_m", "y_m"}
    for charts in GROUPS.values():
        for _, series in charts:
            required.update(series)
    if (not required.issubset(data.dtype.names) or center.shape[1] != 2
            or not np.isfinite(center).all() or not all(np.isfinite(data[k]).all() for k in required)):
        raise ValueError("資料欄位缺失或無效")
    return info, center, data


class LapViewer(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=12)
        self.data = None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="模擬紀錄").pack(side="left")
        self.runs = ttk.Combobox(bar, state="readonly", width=26)
        self.runs.pack(side="left", padx=8)
        self.runs.bind("<<ComboboxSelected>>", self.load)
        ttk.Button(bar, text="重新讀取", command=self.refresh).pack(side="left")
        self.group = ttk.Combobox(bar, state="readonly", values=list(GROUPS), width=16)
        self.group.current(0)
        self.group.pack(side="right")
        self.group.bind("<<ComboboxSelected>>", self.draw)
        ttk.Label(bar, text="圖表  ").pack(side="right")
        self.summary = ttk.Label(self, foreground="#124665", wraplength=900)
        self.summary.pack(anchor="w", pady=9)
        self.checks = ttk.Label(self, foreground="#77532a")
        self.checks.pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(self, bg="#f4f7fa", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        for event in ("<Button-1>", "<B1-Motion>"):
            self.canvas.bind(event, self.pick)
        self.slider = ttk.Scale(self, command=self.cursor)
        self.slider.pack(fill="x", pady=6)
        self.detail = ttk.Label(self)
        self.detail.pack(anchor="w")

    def refresh(self):
        runs = sorted((p.parent.name for p in RESULTS.glob("*/summary.json")), reverse=True)
        selected = self.runs.get() if tuple(runs) == tuple(self.runs["values"]) else ""
        self.runs.configure(values=runs)
        self.runs.set(selected if selected in runs else (runs[0] if runs else ""))
        self.load()

    def load(self, event=None):
        self.data = None
        self.offsets = None
        self.canvas.delete("all")
        self.detail.configure(text="")
        self.checks.configure(text="")
        if not self.runs.get():
            self.summary.configure(text="尚無紀錄。請在工作台外執行 Run-Lap.bat，再按「重新讀取」。")
            return
        try:
            info, center, data = read_run(RESULTS/self.runs.get())
            status = STATUS.get(info["status"], info["status"])
            lap = info.get("lap_time_s")
            headline = f"圈速 {lap:.3f} s" if lap is not None else f"紀錄 {data['time_s'][-1]:.2f} s"
            distance = (f"全長 {info['length_m']:.1f} m" if lap is not None else
                        f"里程 {data['distance_m'][-1]:.1f} / {info['length_m']:.1f} m")
            self.summary.configure(text=(
                f"{status}    {headline}    {distance}"
                f"    極速 {data['speed_kmh'].max():.1f} km/h    最大偏差 {abs(data['error_m']).max():.3f} m"
                f"    {info.get('reason', '')}"))
            self.half = info["width"]/2
            checks = RESULTS/self.runs.get()/"checks.json"
            if checks.exists():
                metrics = json.loads(checks.read_text(encoding="utf8"))
                offsets = np.genfromtxt(checks.with_name("wheel_offsets.csv"), names=True, delimiter=",", ndmin=1)
                if (len(offsets) == len(data) and all(f"{w}_m" in offsets.dtype.names for w in WHEELS)
                        and np.allclose(offsets["time_s"], data["time_s"])):
                    self.offsets = offsets
                self.checks.configure(text=(
                    f"輪心最小邊界餘量 {metrics['min_hub_clearance_m']:+.3f} m"
                    f"  ({metrics['limiting_wheel']} · {metrics['limiting_time_s']:.2f} s)"
                    f"     至少一輪零負荷 {metrics['any_zero_load_samples']} / {metrics['samples']} 筆"
                    "     完圈以車身參考點判定"))
            else:
                self.checks.configure(text="完圈以車身參考點判定。可切換「四輪懸吊」查看各輪負荷。")
        except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
            self.summary.configure(text=f"無法讀取此筆紀錄。{exc}")
            return
        self.center, self.data = center, data
        self.slider.configure(to=len(data)-1)
        self.legend = []
        self.slider.set(0)
        self.draw()

    def draw(self, event=None):
        c, data = self.canvas, self.data
        w, h = c.winfo_width(), c.winfo_height()
        if data is None or w < 400 or h < 250:
            return
        c.delete("all")
        split = int(w*.42)
        self.left, self.right = split+66, w-24
        self.duration = max(.01, data["time_s"][-1])
        self.x = self.left + (self.right-self.left)*data["time_s"]/self.duration
        center = self.center
        scale = min((split-46)/max(.1,np.ptp(center[:,0])), (h-94)/max(.1,np.ptp(center[:,1])))
        mid = (center.max(0)+center.min(0))/2

        def pixels(xy):
            return (xy-mid)*[scale,-scale] + [split/2,h/2]

        c.create_rectangle(0,0,split-6,h,fill="white",outline="")
        c.create_text(16,22,text="行車軌跡   /   灰色為賽道中心線",anchor="w",fill="#314b60")
        c.create_line(*pixels(center).ravel(),width=5,fill="#ccd7e0")
        self.xy = pixels(np.column_stack((data["x_m"],data["y_m"])))
        if len(data)>1:
            c.create_line(*self.xy.ravel(),width=2,fill=COLORS[0])
        x,y = pixels(center[0])
        c.create_rectangle(x-4,y-4,x+4,y+4,fill="#263a51")
        c.create_text(16,h-22,text="■ 起終點    點選軌跡或曲線查看同一時刻",anchor="w",fill="#314b60")
        charts = GROUPS[self.group.get()]
        if self.offsets is not None and self.group.get() == "四輪懸吊":
            charts = [*charts, ("輪心偏差 (m)", {f"{w}_m": w for w in WHEELS})]
        height = (h-26)/len(charts)
        self.legend = []
        for i,(name,series) in enumerate(charts):
            top, bottom = i*height+36, (i+1)*height-12
            c.create_rectangle(split,i*height,w,bottom+7,fill="white",outline="")
            c.create_text(split+12,top-19,text=name,anchor="w",fill="#314b60")
            wheel_offsets = "FL_m" in series
            source = self.offsets if wheel_offsets else data
            bound = "error_m" in series or wheel_offsets
            low = min([ -self.half if bound else 0.] + [source[k].min() for k in series])
            high = max([self.half if bound else 0.] + [source[k].max() for k in series])
            high = max(high,low+.01)

            def ordinate(v):
                return bottom - (v-low)*(bottom-top)/(high-low)

            for value in np.linspace(low,high,3):
                y = ordinate(value)
                c.create_text(self.left-7,y,text=f"{value:.2f}" if high-low<10 else f"{value:.1f}",
                              anchor="e",fill="#546579")
                c.create_line(self.left,y,self.right,y,fill="#dde6ed")
            if bound:
                for value in (-self.half,self.half):
                    c.create_line(self.left,ordinate(value),self.right,ordinate(value),fill="#cc5050",dash=(5,4))
            for j,(key,label) in enumerate(series.items()):
                if len(data)>1:
                    c.create_line(*np.column_stack((self.x,ordinate(source[key]))).ravel(),fill=COLORS[j],width=1.5)
                self.legend.append((self.right-(len(series)-1-j)*min(95,(w-split-145)/len(series)),
                                    top-19,key,label,COLORS[j],source))
        for value in np.linspace(0,self.duration,6):
            x = self.left+(self.right-self.left)*value/self.duration
            c.create_text(x,h-13,text=f"{value:.1f} s",fill="#546579")
        self.cursor(self.slider.get())

    def pick(self, event):
        if self.data is None or not hasattr(self,"xy") or len(self.xy) != len(self.data):
            return
        if event.x < self.left-60:
            i = np.linalg.norm(self.xy-[event.x,event.y],axis=1).argmin()
        else:
            i = abs(self.x-event.x).argmin()
        self.slider.set(int(i))

    def cursor(self, value):
        if self.data is None or not getattr(self, "legend", None) or len(self.xy)!=len(self.data):
            return
        i = round(float(value))
        row = self.data[i]
        c = self.canvas
        c.delete("cursor")
        x,y = self.xy[i]
        c.create_oval(x-6,y-6,x+6,y+6,fill="#ee702c",outline="white",width=2,tags="cursor")
        c.create_line(self.x[i],32,self.x[i],c.winfo_height()-29,fill="#41516b",dash=(3,3),tags="cursor")
        for x,y,key,label,color,source in self.legend:
            digits = 0 if key.startswith("fz_") else (2 if key.endswith('_m') else 1)
            c.create_text(x,y,text=f"{label} {source[key][i]:.{digits}f}",fill=color,anchor="e",tags="cursor")
        self.detail.configure(text=(
            f"{row['time_s']:.2f} s     {row['distance_m']:.2f} m     車速 {row['speed_kmh']:.1f} km/h"
            f"     偏差 {row['error_m']:+.3f} m     轉角 {row['steer_deg']:+.2f}°"
            f"     指令 {row['command_nm']:+.2f} Nm"))
