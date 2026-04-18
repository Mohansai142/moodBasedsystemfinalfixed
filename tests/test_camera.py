from core.camera import VideoCamera

cam = VideoCamera()
frame, _ = cam.get_frame()
print("Frame OK" if frame is not None else "Frame FAIL")
