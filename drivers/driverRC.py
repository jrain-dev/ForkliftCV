#!/usr/bin/env python3
import os, sys, cv2, time, json, numpy as np
from datetime import datetime
from PyQt6 import QtWidgets, QtGui, QtCore
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap, QImage

try:
    from ultralytics import YOLO
except:
    YOLO = None

try:
    from picamera2 import Picamera2
except:
    Picamera2 = None

try:
    import pygame
    pygame.mixer.init()
except:
    pygame = None

# -----------------------
RES = (256,192)
YOLO_PATH = "models/yolo11n-pose.pt"
ALARM_SOUND = "sounds/alarm.mp3"
ZONES_JSON = "zones.json"

# -----------------------
def load_zones(path=ZONES_JSON):
    if os.path.isfile(path):
        with open(path) as f:
            d = json.load(f)
        return np.array(d["cameraA"], np.int32), np.array(d["cameraB"], np.int32)
    return np.array([(20,20),(200,20),(200,150),(20,150)],np.int32), \
           np.array([(30,30),(210,40),(220,170),(50,150)],np.int32)

def save_zones(a,b):
    with open(ZONES_JSON,"w") as f:
        json.dump({"cameraA":a.tolist(),"cameraB":b.tolist()},f,indent=2)

# -----------------------
class CamView(QtWidgets.QLabel):
    R = 6
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame = None
        self.points = []
        self.drag = None
        self.scale_x = self.scale_y = 1
        self.off_x = self.off_y = 0
        self.pix = None
        self.boxes = []
        self.keypoints = []  # new
        self.person_count = 0
        self.alarm_on = False

    def set_points(self, pts):
        self.points = list(map(tuple,pts))
        self.update()

    def update_frame(self, frame):
        if frame is None: return
        self.frame = frame.copy()
        self.draw_overlay()
        self.update()

    def draw_overlay(self):
        if self.frame is None:
            return
        disp = self.frame.copy()

        # Draw YOLO boxes
        for x1,y1,x2,y2 in self.boxes:
            cv2.rectangle(disp,(x1,y1),(x2,y2),(0,255,0),2)

        # Draw pose keypoints safely
        for person_kps in self.keypoints:
            try:
                kps_arr = np.array(person_kps)
                if kps_arr.ndim == 2 and kps_arr.shape[1] == 3:
                    for kx, ky, conf in kps_arr:
                        if conf > 0.3:
                            cv2.circle(disp, (int(kx), int(ky)), 3, (0,0,255), -1)
            except:
                pass

        # Convert to QPixmap
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        h,w,_ = rgb.shape
        qimg = QImage(rgb.data,w,h,w*3,QImage.Format.Format_RGB888)
        self.pix = QPixmap.fromImage(qimg).scaled(
            self.width(), self.height(), Qt.AspectRatioMode.KeepAspectRatio
        )
        dw, dh = self.pix.width(), self.pix.height()
        self.scale_x = dw/w
        self.scale_y = dh/h
        self.off_x = (self.width()-dw)//2
        self.off_y = (self.height()-dh)//2
        self.setPixmap(self.pix)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.pix is None or not self.points: return

        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)

        # Draw polygon
        poly = []
        for x,y in self.points:
            dx = self.off_x + int(x*self.scale_x)
            dy = self.off_y + int(y*self.scale_y)
            poly.append(QtCore.QPoint(dx,dy))
        p.setPen(QtGui.QPen(QtGui.QColor(0,255,0),2))
        p.setBrush(QtGui.QColor(0,255,0,50))
        p.drawPolygon(*poly)

        # Draw alarm border if on
        if self.alarm_on:
            p.setPen(QtGui.QPen(QtGui.QColor(255,0,0),4))
            p.drawRect(1,1,self.width()-2,self.height()-2)

        # Draw person count
        p.setPen(QtGui.QPen(QtGui.QColor(255,255,255),1))
        p.setFont(QtGui.QFont("Arial",12,QtGui.QFont.Weight.Bold))
        p.drawText(10,20,f"People: {self.person_count}")

        p.end()

    # Polygon editing
    def mousePressEvent(self, ev):
        pos = ev.position()
        x,y = int(pos.x()), int(pos.y())
        for i,(px,py) in enumerate(self.points):
            dx = self.off_x + int(px*self.scale_x)
            dy = self.off_y + int(py*self.scale_y)
            if (dx-x)**2 + (dy-y)**2 <= self.R**2*3:
                self.drag=i; return
        ix=int((x-self.off_x)/self.scale_x)
        iy=int((y-self.off_y)/self.scale_y)
        ix=max(0,min(RES[0]-1,ix)); iy=max(0,min(RES[1]-1,iy))
        self.points.append((ix,iy)); self.drag=len(self.points)-1; self.update()

    def mouseMoveEvent(self, ev):
        if self.drag is None: return
        pos=ev.position(); x,y=int(pos.x()), int(pos.y())
        ix=int((x-self.off_x)/self.scale_x); iy=int((y-self.off_y)/self.scale_y)
        ix=max(0,min(RES[0]-1,ix)); iy=max(0,min(RES[1]-1,iy))
        self.points[self.drag]=(ix,iy); self.update()

    def mouseReleaseEvent(self, ev):
        self.drag=None

# -----------------------
class YOLOThread(QtCore.QThread):
    results = QtCore.pyqtSignal(object,object)
    def __init__(self, model):
        super().__init__()
        self.model=model
        self.fa=None; self.fb=None; self.running=True
    def run(self):
        while self.running:
            if self.fa is None or self.fb is None: self.msleep(1); continue
            try:
                ra=self.model(self.fa,imgsz=RES[0],verbose=False)
                rb=self.model(self.fb,imgsz=RES[0],verbose=False)
                self.results.emit(ra, rb)
            except: pass
            self.fa=self.fb=None
    def send(self,a,b): self.fa=a; self.fb=b
    def stop(self): self.running=False

# -----------------------
class Main(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FAST Detection GUI + Pose + Logging")
        main_layout = QtWidgets.QHBoxLayout(self)
        cams_layout = QtWidgets.QVBoxLayout()

        self.camA=CamView(); self.camA.setFixedSize(480,360)
        self.camB=CamView(); self.camB.setFixedSize(480,360)
        cams_layout.addWidget(self.camA); cams_layout.addWidget(self.camB)
        main_layout.addLayout(cams_layout)

        # Logging panel
        self.log_panel=QtWidgets.QTextEdit(); self.log_panel.setReadOnly(True)
        self.log_panel.setFixedWidth(250)
        main_layout.addWidget(self.log_panel)

        # Load zones
        za,zb=load_zones()
        self.camA.set_points(za); self.camB.set_points(zb)

        # Alarm
        self.alarm_on=False
        if pygame and os.path.isfile(ALARM_SOUND):
            pygame.mixer.music.load(ALARM_SOUND)

        # Cameras
        self.use_picam=False
        if Picamera2:
            try:
                self.p1=Picamera2(0); self.p2=Picamera2(1)
                cfg={"size":RES,"format":"RGB888"}
                self.p1.configure(self.p1.create_preview_configuration(cfg))
                self.p2.configure(self.p2.create_preview_configuration(cfg))
                self.p1.start(); self.p2.start(); self.use_picam=True
            except: pass

        if not self.use_picam:
            self.c1=cv2.VideoCapture(0); self.c1.set(cv2.CAP_PROP_FRAME_WIDTH,RES[0])
            self.c1.set(cv2.CAP_PROP_FRAME_HEIGHT,RES[1])
            self.c2=cv2.VideoCapture(1); self.c2.set(cv2.CAP_PROP_FRAME_WIDTH,RES[0])
            self.c2.set(cv2.CAP_PROP_FRAME_HEIGHT,RES[1])

        # YOLO
        self.model=YOLO(YOLO_PATH) if YOLO else None
        self.worker=YOLOThread(self.model) if self.model else None
        if self.worker:
            self.worker.results.connect(self.handle_results)
            self.worker.start()

        # Timer
        self.timer=QTimer(); self.timer.timeout.connect(self.loop); self.timer.start(0)

    def loop(self):
        if self.use_picam:
            fa = self.p1.capture_array()
            fb = self.p2.capture_array()

            # If colors look wrong, enable this line:
            # fa = cv2.cvtColor(fa, cv2.COLOR_RGB2BGR)
            # fb = cv2.cvtColor(fb, cv2.COLOR_RGB2BGR)

        else:
            _,fa=self.c1.read(); _,fb=self.c2.read()
            fa=cv2.resize(fa,RES); fb=cv2.resize(fb,RES)
        self.camA.update_frame(fa); self.camB.update_frame(fb)
        if self.worker: self.worker.send(fa,fb)

    def handle_results(self,resA,resB):
        # Extract boxes and keypoints safely
        for r, cam in [(resA,self.camA),(resB,self.camB)]:
            cam.boxes=[]; cam.keypoints=[]
            try:
                for i, box in enumerate(r[0].boxes):
                    if int(box.cls[0])!=0: continue
                    cam.boxes.append(tuple(map(int, box.xyxy[0])))
                    try:
                        kps = np.array(r[0].keypoints[i])
                        if kps.ndim==2 and kps.shape[1]==3:
                            cam.keypoints.append(kps)
                    except: pass
                cam.person_count=len(cam.boxes)
            except: cam.boxes=[]; cam.keypoints=[]; cam.person_count=0

        # Alarm logic
        A=self.person_in_roi(resA,self.camA.points)
        B=self.person_in_roi(resB,self.camB.points)
        person_detected=A or B
        self.camA.alarm_on=self.camB.alarm_on=person_detected
        if person_detected and not self.alarm_on:
            self.alarm_on=True
            if pygame: pygame.mixer.music.play()
        elif not person_detected and self.alarm_on:
            self.alarm_on=False
            if pygame: pygame.mixer.music.stop()

        # Update log
        t=datetime.now().strftime("%H:%M:%S")
        log_text=f"{t} | CamA: {self.camA.person_count} | CamB: {self.camB.person_count} | Alarm: {'ON' if person_detected else 'OFF'}"
        self.log_panel.append(log_text)
        self.log_panel.verticalScrollBar().setValue(self.log_panel.verticalScrollBar().maximum())

    def person_in_roi(self,results,pts):
        if pts is None or len(pts)<3: return False
        pts=np.array(pts,np.int32)
        try:
            for r in results:
                for b in r[0].boxes:
                    if int(b.cls[0])!=0: continue
                    x1,y1,x2,y2=map(int,b.xyxy[0])
                    cx,cy=(x1+x2)//2,(y1+y2)//2
                    if cv2.pointPolygonTest(pts,(cx,cy),False)>=0: return True
        except: pass
        return False

    def closeEvent(self,ev):
        if self.worker: self.worker.stop()
        ev.accept()

# -----------------------
def main():
    app=QtWidgets.QApplication(sys.argv)
    w=Main(); w.show()
    sys.exit(app.exec())

if __name__=="__main__":
    main()
