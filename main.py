import os
import argparse
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def process_img(img, detector):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    detection_result = detector.detect(mp_image)
    
    if detection_result.detections:
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            x1, y1, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
            cv2.rectangle(img, (x1,y1), (x1+w, y1+h), (0,255,0), 5)
            img[y1:y1+h, x1:x1+w] = cv2.blur(img[y1:y1+h, x1:x1+w], (30,30))

    return img

args = argparse.ArgumentParser()
args.add_argument("--mode", default='webcam')
args.add_argument("--filePath", default='./data/vid.mp4')

args = args.parse_args()

base_options = python.BaseOptions(model_asset_path='detector.tflite')
options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.5)

with vision.FaceDetector.create_from_options(options) as detector:
    if args.mode in ["image"]:
        img = cv2.imread(args.filePath)
        img = process_img(img, detector)
        cv2.imwrite(os.path.join('output', 'output.jpg'), img)
    elif args.mode in ['video']:
        cap = cv2.VideoCapture(args.filePath)
        res, frame = cap.read()
        output_video = cv2.VideoWriter(os.path.join('.', 'output', 'output.mp4'), cv2.VideoWriter_fourcc(*'MP4V'), 25, (frame.shape[1], frame.shape[0]))
        while res:
            frame = process_img(frame, detector)
            output_video.write(frame)
            res, frame = cap.read()
        cap.release()
    else:
        cap = cv2.VideoCapture(0)
        while True:
            res, frame = cap.read()
            if not res:
                break
            frame = process_img(frame, detector)
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
    cv2.destroyAllWindows()

