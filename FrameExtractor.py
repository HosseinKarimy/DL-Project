import cv2
import os

video_path = 'gfp.mp4'  # آدرس ویدیوی خودت
output_dir = 'extracted_frames_1'
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
fps = int(cap.get(cv2.CAP_PROP_FPS))  # تعداد فریم‌ها در هر ثانیه ویدیو
frame_count = 0
saved_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # هر ۱ ثانیه یک‌بار (به اندازه تعداد fps) یک فریم رو ذخیره کن
    if frame_count % fps == 0:
        frame_name = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
        cv2.imwrite(frame_name, frame)
        saved_count += 1
        
    frame_count += 1

cap.release()
print(self_reply:=f"موفقیت‌آمیز بود! {saved_count} فریم در پوشه '{output_dir}' ذخیره شد.")