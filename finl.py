# pip install -U google-genai opencv-python pillow numpy
# python final.py



import cv2
from PIL import Image
import os
import numpy as np
from google import genai
from google.genai import types
from datetime import datetime
import json
import firebase_admin
from firebase_admin import credentials, db

cred = credentials.Certificate("serviceAccountKey.json")  # Replace with your Firebase Admin SDK JSON file path
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://chat-aba8f-default-rtdb.firebaseio.com/'
})


def update_firebase(class_name):
    ref = db.reference('Monitoring')
    data = {
        'status': class_name,
    }
    ref.set(data)


# ====================== GEMINI SETUP ======================
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("⚠️ GEMINI_API_KEY not found in environment.")
    api_key = 'AIzaSyBs1MWHCJl09N86_NHuDdilmeBzwHj2t4U'

if not api_key:
    print("❌ No API key provided. Exiting.")
    exit()

client = genai.Client(api_key=api_key)
model_name = "gemini-3-flash-preview"

print("✅ Gemini client initialized successfully!\n")

# ====================== DATA FOLDER ======================
DATA_FOLDER = "./data"
os.makedirs(DATA_FOLDER, exist_ok=True)

history_file = os.path.join(DATA_FOLDER, "room_history.json")
history = []

if os.path.exists(history_file):
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            history = json.load(f)
        print(f"📂 Loaded {len(history)} previous analyses.\n")
    except:
        pass

# ====================== WEBCAM ======================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"📹 Camera: {frame_width}×{frame_height} @ {fps:.1f} fps")
print("\n=== Controls ===")
print("SPACE = Capture + Analysis + Save to ./data")
print("r     = Set reference object size")
print("q     = Quit\n")

# Global variables for manual measurement
clicked_points = []
pixels_per_cm = None
reference_real_cm = None

def click_event(event, x, y, flags, param):
    global clicked_points, pixels_per_cm, reference_real_cm
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        cv2.circle(param, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Captured Image - Click Points", param)

        if len(clicked_points) == 2:
            pt1 = clicked_points[0]
            pt2 = clicked_points[1]
            pixel_dist = np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

            if pixels_per_cm is None and reference_real_cm is not None:
                if pixel_dist > 15:
                    pixels_per_cm = pixel_dist / reference_real_cm
                    print(f"✅ Scale set: {pixels_per_cm:.2f} px/cm")
                else:
                    print("⚠️ Points too close. Try again.")
            else:
                if pixels_per_cm and pixels_per_cm > 0:
                    real_cm = pixel_dist / pixels_per_cm
                    real_m = real_cm / 100
                    print(f"📏 Measured: {real_cm:.1f} cm ({real_m:.2f} m)")

            clicked_points.clear()

# ====================== MAIN LOOP ======================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.putText(frame, f"Res: {frame_width}x{frame_height}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if pixels_per_cm:
        cv2.putText(frame, f"Scale: {pixels_per_cm:.2f} px/cm", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(frame, "SPACE=Capture | r=Ref | q=Quit", (10, frame_height-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Live Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        try:
            ref_input = input("\nEnter real size of reference in cm (e.g. 21 for A4 width): ")
            reference_real_cm = float(ref_input)
            pixels_per_cm = None
            print(f"→ Reference set to {reference_real_cm} cm")
        except ValueError:
            print("❌ Invalid number.")

    elif key == ord(' '):
        print("\n📸 Capturing room...")
        captured_frame = frame.copy()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        img_path = os.path.join(DATA_FOLDER, f"room_capture_{timestamp}.jpg")
        cv2.imwrite(img_path, captured_frame)
        print(f"✅ Image saved: {img_path}")

        rgb_frame = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # Very strict prompt to prevent truncation
        prompt = """
        You are an expert room analyst. Look at the image and reply with EXACTLY these 5 lines. 
        Do not add any extra text, explanations, or greetings.

        Width: X.X meters
        Depth: X.X meters
        Usage: short phrase
        Main objects: short list
        Lighting: short description

        Estimate width and depth realistically using furniture scale and reference object if visible.
        Always fill both Width and Depth.
        """

        try:
            print("Sending to Gemini...")
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, pil_image],
                config=types.GenerateContentConfig(
                    max_output_tokens=1500,
                    temperature=0.4,
                    stop_sequences=["Here's", "Analysis", "\n\n\n"]
                )
            )

            gemini_text = response.text.strip()
            print("\n🔍 ROOM ANALYSIS:")
            print("=" * 70)
            print(gemini_text)
            print("=" * 70)
            # Save analysis
            txt_path = os.path.join(DATA_FOLDER, f"room_capture_{timestamp}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(gemini_text)

            # Update history
            history.append({
                "timestamp": timestamp,
                "image": f"room_capture_{timestamp}.jpg",
                "description": gemini_text[:300]
            })
            
            update_firebase(gemini_text)
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

            print(f"✅ Analysis saved to {txt_path}")

        except Exception as e:
            print(f"❌ Gemini error: {e}")

        # Measurement window (manual accurate distance)
        meas_frame = captured_frame.copy()
        cv2.namedWindow("Captured Image - Click Points")
        cv2.setMouseCallback("Captured Image - Click Points", click_event, param=meas_frame)
        cv2.imshow("Captured Image - Click Points", meas_frame)

        print("\n→ Click TWO ends of your reference object first (to set scale)")
        print("   Then click any two points (e.g. wall-to-wall) for real distance.\n")

        while True:
            k = cv2.waitKey(1) & 0xFF
            if k == 27 or cv2.getWindowProperty("Captured Image - Click Points", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()

    elif key == ord('q') or key == ord('Q'):
        print("👋 Exiting... All data saved in ./data folder")
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Program ended.")