import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import tkinter as tk
from tkinter import Label, Button, filedialog, ttk
from PIL import Image, ImageTk
import threading

# Define your class labels
class_labels = ['backhand_net', 'backhand_clear', 'backhand_smash', 'forehand_net', 'forehand_smash']

# Initialize and fit the LabelEncoder with the class labels
label_encoder = LabelEncoder()
label_encoder.fit(class_labels)

# Load the pre-trained model
model = load_model('ConvLSTM_model.h5')

# Initialize a list to hold the last 33 frames
frame_sequence = []

# Define a function to provide reasons for bad shot
def get_bad_shot_reason(shot_type):
    bad_shot_reasons = {
        'backhand_net': "The shot was too low and landed in the net.",
        'backhand_clear': "The shot lacked power and didn't clear the opponent's side.",
        'backhand_smash': "The shot was too weak and didn't make it past the opponent.",
        'forehand_net': "The shot was too soft and landed in the net.",
        'forehand_smash': "The shot was poorly timed and didn't hit with the correct angle."
    }
    return bad_shot_reasons.get(shot_type, "Shot quality is good.")

# Define the function to make predictions on frames
def predict_shot(frames):
    if len(frames) < 33:
        return "Insufficient Data", 0, "Insufficient Data"  # Not enough frames for prediction

    # Preprocess the frames (assumed to be normalized already)
    input_data = np.array(frames).reshape(1, 33, 1, 2, 1)  # Reshape to (1, 33, 2)

    # Get prediction
    prediction = model.predict(input_data)
    predicted_class = np.argmax(prediction, axis=1)[0]  # Get the index of the highest probability class

    # Decode the class index to get the class label
    predicted_class_label = label_encoder.inverse_transform([predicted_class])[0]

    # Generate a random shot quality rating for demonstration (replace with model-based rating if available)
    shot_quality = np.random.randint(1, 6)  # Rating from 1 to 5
    
    # Get the reason for the shot quality
    shot_quality_reason = get_bad_shot_reason(predicted_class_label) if shot_quality < 3 else "Shot quality is good."

    return predicted_class_label,shot_quality, shot_quality_reason

# Set up the video capture and UI update function
def video_capture(video_source=0):
    global frame_sequence  # Declare frame_sequence as global to access it

    cap = cv2.VideoCapture(video_source)  # Use provided video source

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame for display
        cv2_resized = cv2.resize(frame, (320, 240))  # Reduced size for faster processing
        cv2_image = cv2.cvtColor(cv2_resized, cv2.COLOR_BGR2RGB)

        # Example feature extraction (replace with your actual features)
        features = np.mean(cv2_image, axis=(0, 1))[:2]  # Get mean color values (RGB)
        frame_sequence.append(features)  # Add the new frame features to the sequence

        # Ensure `frame_sequence` contains at most 33 frames
        frame_sequence = frame_sequence[-33:]

        # Proceed to prediction only if sufficient frames are available
        if len(frame_sequence) == 33:
            class_label, shot_quality, shot_quality_reason = predict_shot(frame_sequence)
            display_text.set(f"Shot Type: {class_label} | Quality: {shot_quality}/5 | Reason: {shot_quality_reason}")
        else:
            display_text.set("Collecting frames for prediction...")

        # Convert the frame to ImageTk format
        img = Image.fromarray(cv2_image)
        imgtk = ImageTk.PhotoImage(image=img)

        # Update the label with the frame
        camera_label.imgtk = imgtk
        camera_label.configure(image=imgtk)

        # Refresh the UI
        root.update_idletasks()
        root.update()

    cap.release()

# Function to open a video file
def open_video_file():
    file_path = filedialog.askopenfilename(title="Select a Video File", 
                                             filetypes=[("Video Files", "*.mp4;*.avi;*.mov")])
    if file_path:
        threading.Thread(target=video_capture, args=(file_path,)).start()

# Function to update available camera options based on selected camera count
def update_camera_options(event):
    # Clear current options
    camera_dropdown['menu'].delete(0, 'end')
    
    # Add new camera options based on selected number
    num_cameras = int(camera_count_var.get())
    camera_choices = [f"Camera {i}" for i in range(num_cameras)]
    camera_dropdown_var.set(camera_choices[1])  # Set default selected camera
    
    # Update dropdown menu
    for choice in camera_choices:
        camera_dropdown['menu'].add_command(label=choice, command=tk._setit(camera_dropdown_var, choice))

# Function to start video capture based on selected camera
def start_selected_camera():
    camera_index = int(camera_dropdown_var.get().split()[-1])  # Extract camera index from selection
    threading.Thread(target=video_capture, args=(camera_index,)).start()

# Set up the main UI window
root = tk.Tk()
root.title("Badminton Shot Prediction")
root.geometry("800x600")
root.configure(bg='#87CEEB')  # Sky blue background

# Use a frame for rounded corners
frame = tk.Frame(root, bg='white', bd=10, relief="groove")
frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

# Style configuration for ttk
style = ttk.Style()
style.configure('TLabel', font=('Helvetica', 14), background='white')
style.configure('TButton', font=('Helvetica', 12), padding=10)

# Display label for camera feed
camera_label = Label(frame, bg='white')
camera_label.pack(pady=10)

# Display text for shot type and quality
display_text = tk.StringVar()
display_text.set("Shot Type: N/A | Quality: N/A | Reason: N/A")
display_label = Label(frame, textvariable=display_text, font=("Arial", 16), bg='white')
display_label.pack(pady=10)

# Button to load a video file
load_video_button = Button(frame, text="Load Video File", command=open_video_file, bg='#FF6347', fg='white', font=('Arial', 12, 'bold'))
load_video_button.pack(pady=10)

# Dropdown to select number of cameras
camera_count_var = tk.StringVar()
camera_count_label = Label(frame, text="Select number of cameras:", bg='white', font=('Arial', 12))
camera_count_label.pack(pady=5)
camera_count_dropdown = ttk.Combobox(frame, textvariable=camera_count_var, values=[str(i) for i in range(1, 6)], state="readonly")
camera_count_dropdown.pack(pady=5)
camera_count_dropdown.bind("<<ComboboxSelected>>", update_camera_options)

# Dropdown to select which camera to use
camera_dropdown_var = tk.StringVar()
camera_dropdown_label = Label(frame, text="Select camera:", bg='white', font=('Arial', 12))
camera_dropdown_label.pack(pady=5)
camera_dropdown = ttk.OptionMenu(frame, camera_dropdown_var, '')
camera_dropdown.pack(pady=5)

# Button to start the selected camera
start_camera_button = Button(frame, text="Start Camera", command=start_selected_camera, bg='#4CAF50', fg='white', font=('Arial', 12, 'bold'))
start_camera_button.pack(pady=10)

# Run the Tkinter main loop
root.mainloop()
