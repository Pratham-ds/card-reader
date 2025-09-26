import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import pytesseract
import cv2
import re
import numpy as np

# Set Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------- IMAGE SELECTION (MULTIPLE) ----------
def select_image():
    file_paths = filedialog.askopenfilenames(
        title="Select Business Card Images",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp")]
    )
    if file_paths:
        for path in file_paths:
            extract_text(path)

def extract_text(image_path):
    try:
        img = Image.open(image_path)
        raw_text = pytesseract.image_to_string(img)
        entities = extract_entities(raw_text)
        show_entities_window(entities)
    except Exception as e:
        messagebox.showerror("Error", f"Failed to extract text:\n{e}")

# ---------- LIVE SCAN WITH CARD DETECTION ----------
def live_scan():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Cannot open camera")
        return

    messagebox.showinfo("Info", "Place the business card in view.\nPress 's' to scan, 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

        # Adaptive threshold + Morphology for better edges
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        kernel = np.ones((3,3), np.uint8)
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        edges = cv2.Canny(morph, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        card_contour = None
        max_area = 0

        for cnt in contours:
            approx = cv2.approxPolyDP(cnt, 0.02*cv2.arcLength(cnt, True), True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and area > max_area:
                # Filter by aspect ratio
                pts = approx.reshape(4,2)
                width = np.linalg.norm(pts[0]-pts[1])
                height = np.linalg.norm(pts[0]-pts[3])
                ratio = width / height if width > height else height / width
                if 1.5 < ratio < 2.5:  # typical business card
                    max_area = area
                    card_contour = approx

        # Draw detected card rectangle
        if card_contour is not None:
            cv2.drawContours(frame_resized, [card_contour], -1, (0,255,0), 2)

        cv2.imshow("Live Camera - Press 's' to scan", frame_resized)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if card_contour is not None:
                # Perspective transform to crop the card
                pts = card_contour.reshape(4,2)
                pts_new = order_points(pts)
                (tl, tr, br, bl) = pts_new
                widthA = np.linalg.norm(br-bl)
                widthB = np.linalg.norm(tr-tl)
                maxWidth = max(int(widthA), int(widthB))
                heightA = np.linalg.norm(tr-br)
                heightB = np.linalg.norm(tl-bl)
                maxHeight = max(int(heightA), int(heightB))

                dst = np.array([
                    [0,0],
                    [maxWidth-1,0],
                    [maxWidth-1,maxHeight-1],
                    [0,maxHeight-1]
                ], dtype="float32")

                M = cv2.getPerspectiveTransform(pts_new, dst)
                warp = cv2.warpPerspective(frame_resized, M, (maxWidth, maxHeight))

                text = pytesseract.image_to_string(warp)
            else:
                # Fallback: OCR the whole frame if no rectangle detected
                text = pytesseract.image_to_string(frame_resized)

            if not text.strip():
                text = "[No text detected]"
            show_entities_window(extract_entities(text))

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # top-right
    rect[3] = pts[np.argmax(diff)] # bottom-left
    return rect

# ---------- ENTITY EXTRACTION FUNCTION ----------
def extract_entities(text):
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    phone_pattern = r"(\+?\d[\d\s\-\(\)]{7,}\d)"
    
    email = ""
    phone = ""
    address = ""
    name_or_title = ""

    for line in lines:
        if re.search(email_pattern, line) and not email:
            email = re.search(email_pattern, line).group()
        elif re.search(phone_pattern, line) and not phone:
            phone = re.search(phone_pattern, line).group()
        elif not name_or_title:
            name_or_title = line
        else:
            address += line + ", "

    address = address.rstrip(", ")

    return {
        "Name/Title": name_or_title,
        "Email": email,
        "Phone": phone,
        "Address": address
    }

# ---------- DISPLAY ENTITIES ----------
def show_entities_window(entities):
    window = tk.Toplevel(root)
    window.title("Extracted Business Card Info")
    window.geometry("500x300")

    for i, (key, value) in enumerate(entities.items()):
        tk.Label(window, text=f"{key}:", font=("Arial", 12, "bold")).grid(row=i, column=0, sticky="e", padx=10, pady=5)
        tk.Label(window, text=value, font=("Arial", 12)).grid(row=i, column=1, sticky="w", padx=10, pady=5)

# ---------- MAIN GUI ----------
root = tk.Tk()
root.title("Business Card Scanner")
root.geometry("400x250")

label = tk.Label(root, text="Select business card images or scan live", font=("Arial", 12))
label.pack(pady=20)

select_btn = tk.Button(root, text="Select Images", font=("Arial", 12), command=select_image)
select_btn.pack(pady=5)

live_btn = tk.Button(root, text="Live Camera Scan", font=("Arial", 12), command=live_scan)
live_btn.pack(pady=5)

root.mainloop()
