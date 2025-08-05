import tkinter as tk
from tkinter import filedialog, simpledialog, Toplevel
from tkinter import ttk  # For the Progressbar
from PIL import Image, ImageTk
import threading
import time  # Simulate processing
import random  # Simulate color clusters and related clusters
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class VideoSceneUnderstandingUI:
    def __init__(self, master):
        self.master = master
        master.title("Video Scene Understanding with GoogleNet")

        self.master.configure(bg="#080808")  # Very dark background, almost black
        self.text_color = "#e6f4f1"  # Very light cyan, almost white
        self.button_bg = "#3b82f6"  # Blue
        self.button_fg = "#f5f5f5"  # Off-white
        self.button_active_bg = "#6366f1"  # A brighter blue on active
        self.entry_bg = "#1f2937" # Darker gray
        self.entry_fg = "#e0f2fe"
        self.progress_bar_color = "#f472b6"  # Pink
        self.highlight_color = "#f94144" # Reddish
        self.info_color = "#8b5cf6"  # Bluish

        self.video_path = tk.StringVar()
        self.processing_active = False
        self.features_list = []  # To store extracted features (replace with actual data)
        self.frame_indices = [] # To store corresponding frame indices
        self.current_frame_tk = None # To hold the current frame for display
        self.clusters_data = {} # To store cluster info for each frame

        # --- UI Elements ---
        self.select_button = tk.Button(master, text="Select Video to Process", command=self.select_video, width=25)
        self.select_button.pack(pady=10)

        self.status_label = tk.Label(master, text="", bg="#080808", fg=self.text_color)
        self.status_label.pack(pady=5)

        self.output_text = tk.Text(master, height=10, state=tk.DISABLED, bg=self.entry_bg, fg=self.entry_fg, insertbackground=self.text_color)
        self.output_text.pack(padx=10, pady=5)

        self.progress_bar = ttk.Progressbar(master, mode='indeterminate')

        # --- Output Window (will be created later) ---
        self.output_window = None
        self.frame_canvas = None
        self.cluster_info_label = None
        self.plot_window = None

    def select_video(self):
        if not self.processing_active:
            file_path = filedialog.askopenfilename(
                title="Select a Video File",
                filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv")]
            )
            if file_path:
                self.video_path.set(file_path)
                self.status_label.config(text="Video Selected: " + file_path, fg=self.info_color)
                self.select_button.config(text="Video Selected", state=tk.DISABLED)
                self.start_processing()

    def start_processing(self):
        if self.video_path.get():
            self.processing_active = True
            self.progress_bar.pack(pady=5, fill=tk.X, padx=10)
            self.progress_bar.start(10)  # Start indeterminate progress

            # Disable the select button during processing
            self.select_button.config(state=tk.DISABLED)
            self.features_list = []
            self.frame_indices = []
            self.clusters_data = {}
            self.log_message("Extracting features and showing frames...", color=self.highlight_color)

            # Create a new top-level window for output
            self.output_window = Toplevel(self.master, background='black')
            self.output_window.title("Frame Analysis")
            self.frame_canvas = tk.Canvas(self.output_window, width=400, height=300)
            self.frame_canvas.pack(padx=10, pady=10)
            self.cluster_info_label = tk.Label(self.output_window, text="")
            self.cluster_info_label.pack(pady=5)

            # Start the processing in a separate thread to avoid freezing the UI
            threading.Thread(target=self.process_video_and_display).start()

    def process_video_and_display(self):
        video_file = self.video_path.get()
        try:
            import cv2
            cap = cv2.VideoCapture(video_file)
            if not cap.isOpened():
                self.log_message("Error: Could not open video.", color="#dc2626")
                self.processing_complete()
                return

            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Simulate GoogleNet feature extraction (replace with your actual logic)
                # For demonstration, we'll use a flattened and slightly modified frame
                resized_frame = cv2.resize(frame, (224, 224))
                features = resized_frame.flatten() + np.random.rand(224 * 224 * 3) * 10  # Add some noise
                self.features_list.append(features)
                self.frame_indices.append(frame_count)

                # Simulate clustering and color assignment for each frame
                num_clusters = random.randint(2, 5)
                clusters = {f"Cluster {i+1}": random.choice(['red', 'green', 'blue', 'yellow', 'purple'])
                            for i in range(num_clusters)}
                related_clusters = {cluster: [c for c in clusters if c != cluster and random.random() < 0.5]
                                    for cluster in clusters}
                self.clusters_data[frame_count] = {"clusters": clusters, "related": related_clusters}

                self.update_frame_display(frame, clusters, related_clusters)
                self.log_message(f"Processed and displayed frame: {frame_count}", color=self.text_color)
                time.sleep(0.04) # Adjust for desired playback speed

                frame_count += 1

            cap.release()
            self.log_message("Video processing complete. Starting PCA and Clustering on all features...", color=self.text_color)

            if self.features_list:
                # PCA on all extracted features
                pca = PCA(n_components=2)
                features_2d = pca.fit_transform(self.features_list)

                # Clustering with KMeans on the reduced features
                n_clusters = 4 # You can make this configurable
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = kmeans.fit_predict(features_2d)

                self.log_message("PCA and Clustering complete. Displaying cluster results.", color=self.text_color)
                self.display_cluster_results(features_2d, labels, n_clusters)
            else:
                self.log_message("No features extracted.", color="#dc2626")

        except ImportError:
            self.log_message("Error: OpenCV (cv2) not found. Please install it.", color="#dc2626")
        except Exception as e:
            self.log_message(f"An error occurred: {e}", color="#dc2626")

        self.processing_complete()

    def update_frame_display(self, frame, clusters, related_clusters, color="#ffffff"):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = img.resize((400, 300))  # Resize for display
        self.current_frame_tk = ImageTk.PhotoImage(img)
        if self.output_window and self.frame_canvas:
            self.frame_canvas.config(bg="#080808") 
            self.frame_canvas.create_image(0, 0, anchor=tk.NW, image=self.current_frame_tk)
            self.frame_canvas.image = self.current_frame_tk  # Keep a reference!

            cluster_text = "Color Clusters:\n"
            for cluster, color in clusters.items():
                cluster_text += f"- {cluster}: {color}\n"
            cluster_text += "\nRelated Clusters:\n"
            for cluster, related in related_clusters.items():
                if related:
                    cluster_text += f"- {cluster}: {', '.join(related)}\n"

            self.cluster_info_label.config(text=cluster_text, bg="#080808", fg=self.text_color)

    def display_cluster_results(self, features_2d, labels, n_clusters):
        # Create a new top-level window for the plot
        self.plot_window = Toplevel(self.master)
        self.plot_window.title("Cluster Visualization")
        self.plot_window.configure(bg="#080808")

        fig, ax = plt.subplots(facecolor="#080808")
        scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis')
        ax.set_title("Scene Clustering from Video using GoogleNet")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.tick_params(colors="#d1d5db")  # Lighter tick colors
        ax.spines['bottom'].set_color('#4b5563')
        ax.spines['top'].set_color('#4b5563')
        ax.spines['left'].set_color('#4b5563')
        ax.spines['right'].set_color('#4b5563')

        # Add a legend
        legend1 = ax.legend(*scatter.legend_elements(), title="Clusters", labelcolor='black')
        ax.add_artist(legend1)

        canvas = FigureCanvasTkAgg(fig, master=self.plot_window)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        canvas.draw()

        # Create a new top-level window for frame outputs
        cluster_output_window = Toplevel(self.master)
        cluster_output_window.title("Cluster Frame Outputs")
        cluster_output_window.configure(bg="#080808")

        cap = cv2.VideoCapture(self.video_path.get()) # Reopen video

        for cluster_id in range(n_clusters):
            cluster_indices = np.where(labels == cluster_id)[0]
            if cluster_indices.size > 0:
                cluster_frame = tk.LabelFrame(cluster_output_window, text=f"Cluster {cluster_id}", bg="#1f2937", fg=self.text_color,)
                cluster_frame.pack(padx=10, pady=10)
                displayed_count = 0
                for i, frame_index_in_features in enumerate(cluster_indices):
                    if displayed_count >= 5: # Show up to 5 frames per cluster
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_indices[frame_index_in_features])
                    ret, frame = cap.read()
                    if ret:
                        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        img = img.resize((150, 100)) # Resize for display
                        img_tk = ImageTk.PhotoImage(img)
                        frame_label = tk.Label(cluster_frame, image=img_tk, bg="#1f2937")
                        frame_label.image = img_tk # Keep a reference
                        frame_label.pack(side=tk.LEFT, padx=5, pady=5)
                        displayed_count += 1
        cap.release()

    def log_message(self, message, color="#ffffff"):
        self.output_text.config(state=tk.NORMAL)
        self.output_text.insert(tk.END, message + "\n")
        self.output_text.see(tk.END)  # Scroll to the latest message
        self.output_text.config(state=tk.DISABLED)

    def processing_complete(self):
        self.processing_active = False
        self.progress_bar.stop()
        self.progress_bar.pack_forget()
        self.select_button.config(text="Select Another Video", state=tk.NORMAL, bg=self.button_bg, fg=self.button_fg, activebackground=self.button_active_bg)

if __name__ == "__main__":
    root = tk.Tk()
    app = VideoSceneUnderstandingUI(root)
    root.mainloop()