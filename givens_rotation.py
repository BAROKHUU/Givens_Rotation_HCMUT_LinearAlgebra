import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import math
from numba import jit 
import matplotlib.pyplot as plt

# =========================================================
# CÁC HÀM TOÁN HỌC HỖ TRỢ XOAY 3D 
# =========================================================
def rotation_matrix_x(angle_deg):
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

def rotation_matrix_y(angle_deg):
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

def rotation_matrix_z(angle_deg):
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

def compute_homography(src_pts, dst_pts):
    A, b = [], []
    for (u, v), (x, y) in zip(src_pts, dst_pts):
        A.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        A.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        b.extend([x, y])
    h = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)

def pil_perspective_coeffs_from_homography(H):
    H_inv = np.linalg.inv(H)
    H_inv /= H_inv[2, 2]
    return H_inv.flatten()[:8]

class GivensImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ứng dụng Phép quay Givens (Tối ưu 3D & QR)")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        app_width = int(screen_width * 0.85) 
        app_height = int(screen_height * 0.8)
        x_pos = int((screen_width - app_width) / 2)
        y_pos = int((screen_height - app_height) / 2)
        self.root.geometry(f"{app_width}x{app_height}+{x_pos}+{y_pos}")
        
        self.RAW_image_cv = None       
        self.INPUT_image_cv = None     
        self.PROCESSED_image_cv = None 
        
        self.raw_size_kb = 0.0
        self.input_size_kb = 0.0
        self.input_elements = 0 
        
        self.rot_mode = tk.StringVar(value="2D")
        self.angle_2d_z = tk.DoubleVar(value=0) 
        self.angle_3d_x = tk.StringVar(value="0")
        self.angle_3d_y = tk.StringVar(value="0")
        self.angle_3d_z = tk.StringVar(value="0")
        
        self.setup_ui()
        
    def setup_ui(self):
        control_frame = tk.Frame(self.root, width=300, bg="#f0f0f0", padx=10, pady=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(control_frame, text="1. Nạp ảnh", font=("Arial", 10, "bold"), bg="#f0f0f0").pack(anchor="w")
        tk.Button(control_frame, text="Chọn ảnh", command=self.load_image, bg="#4CAF50", fg="white").pack(fill=tk.X, pady=5)
        tk.Frame(control_frame, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, pady=10)
        
##########################--------------------------------------------------------------------------
        tk.Label(control_frame, text="2. Xoay ảnh (Givens 3D)", font=("Arial", 10, "bold"), bg="#f0f0f0").pack(anchor="w")
        mode_frame = tk.Frame(control_frame, bg="#f0f0f0")
        mode_frame.pack(fill=tk.X)
        tk.Radiobutton(mode_frame, text="Dùng 2D", variable=self.rot_mode, value="2D", bg="#f0f0f0").pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Dùng 3D", variable=self.rot_mode, value="3D", bg="#f0f0f0").pack(side=tk.LEFT)

        frame_2d = tk.LabelFrame(control_frame, text="Cấu hình 2D", bg="#f0f0f0")
        frame_2d.pack(fill=tk.X, pady=5)      
        row_2d = tk.Frame(frame_2d, bg="#f0f0f0")
        row_2d.pack(fill=tk.X, pady=2)
        tk.Label(row_2d, text="Góc Z (độ):", bg="#f0f0f0").pack(side=tk.LEFT)
        entry_2d = tk.Entry(row_2d, textvariable=self.angle_2d_z, width=10)
        entry_2d.pack(side=tk.LEFT, padx=5)
        entry_2d.bind('<Return>', self.rotate_image)
        tk.Scale(frame_2d, from_=-360, to=360, orient=tk.HORIZONTAL, variable=self.angle_2d_z, command=self.rotate_image).pack(fill=tk.X)
        
        frame_3d = tk.LabelFrame(control_frame, text="Cấu hình 3D (Nhập số)", bg="#f0f0f0")
        frame_3d.pack(fill=tk.X, pady=5)
        for label, var in [("X (Nghiêng dọc):", self.angle_3d_x), ("Y (Nghiêng ngang):", self.angle_3d_y), ("Z (Xoay phẳng):", self.angle_3d_z)]:
            row = tk.Frame(frame_3d, bg="#f0f0f0")
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, bg="#f0f0f0", width=15, anchor="w").pack(side=tk.LEFT)
            entry_3d = tk.Entry(row, textvariable=var, width=10)
            entry_3d.pack(side=tk.LEFT)
            entry_3d.bind('<Return>', self.rotate_image)
            
        tk.Button(control_frame, text="Thực hiện Xoay Givens", command=self.rotate_image, bg="#2196F3", fg="white").pack(fill=tk.X, pady=10)
        tk.Frame(control_frame, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, pady=10)
        
############################---------------------------------------------------------------------------
        tk.Label(control_frame, text="3. Xử lý Ma trận (QR Givens)", font=("Arial", 10, "bold"), bg="#f0f0f0").pack(anchor="w")
        self.mode_var = tk.IntVar(value=0)
        
        tk.Radiobutton(control_frame, text="1: Nén ảnh (Nhập % giữ lại)", variable=self.mode_var, value=1, bg="#f0f0f0", anchor="w").pack(fill=tk.X)
        self.compression_var = tk.StringVar(value="0")
        tk.Entry(control_frame, textvariable=self.compression_var, width=10).pack(anchor="w", padx=25, pady=(0,5))
        
        tk.Radiobutton(control_frame, text="2: Khử nhiễu (Nhập Ngưỡng 0-1)", variable=self.mode_var, value=2, bg="#f0f0f0", anchor="w").pack(fill=tk.X)
        self.denoise_thresh = tk.StringVar(value="0.000")
        tk.Entry(control_frame, textvariable=self.denoise_thresh, width=10).pack(anchor="w", padx=25, pady=(0,5))

        tk.Button(control_frame, text="Xử lý Chế độ đã chọn", command=self.process_advanced_mode, bg="#FF9800", fg="white").pack(fill=tk.X, pady=10)
        tk.Frame(control_frame, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, pady=10)

############################---------------------------------------------------------------------------
        tk.Label(control_frame, text="4. Xuất file", font=("Arial", 10, "bold"), bg="#f0f0f0").pack(anchor="w")
        tk.Button(control_frame, text="Tải ảnh về", command=self.save_image, bg="#607D8B", fg="white").pack(fill=tk.X, pady=5)

############################---------------------------------------------------------------------------
        display_frame = tk.Frame(self.root)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.frame_raw = tk.Frame(display_frame, bd=2, relief=tk.RIDGE)
        self.frame_raw.place(relx=0.0, rely=0, relwidth=0.32, relheight=0.9)
        tk.Label(self.frame_raw, text="Ảnh Gốc", font=("Arial", 12, "bold")).pack(side=tk.TOP, pady=5)
        self.lbl_raw_img = tk.Label(self.frame_raw)
        self.lbl_raw_img.pack(expand=True)
        self.lbl_raw_info = tk.Label(self.frame_raw, text="0x0 | 0.00 KB\nMa trận: 0 phần tử", fg="blue", font=("Arial", 10))
        self.lbl_raw_info.pack(side=tk.BOTTOM, pady=10)

        self.frame_input = tk.Frame(display_frame, bd=2, relief=tk.RIDGE)
        self.frame_input.place(relx=0.34, rely=0, relwidth=0.32, relheight=0.9)
        tk.Label(self.frame_input, text="Ảnh Input", font=("Arial", 12, "bold")).pack(side=tk.TOP, pady=5)
        self.lbl_input_img = tk.Label(self.frame_input)
        self.lbl_input_img.pack(expand=True)
        self.lbl_input_info = tk.Label(self.frame_input, text="0x0 | 0.00 KB\nMa trận: 0 phần tử", fg="black", font=("Arial", 10))
        self.lbl_input_info.pack(side=tk.BOTTOM, pady=10)

        self.frame_output = tk.Frame(display_frame, bd=2, relief=tk.RIDGE)
        self.frame_output.place(relx=0.68, rely=0, relwidth=0.32, relheight=0.9)
        tk.Label(self.frame_output, text="Ảnh Output", font=("Arial", 12, "bold")).pack(side=tk.TOP, pady=5)
        self.lbl_output_img = tk.Label(self.frame_output)
        self.lbl_output_img.pack(expand=True)
        self.lbl_output_info = tk.Label(self.frame_output, text="0x0 | 0.00 KB\nMa trận: 0 phần tử", fg="red", font=("Arial", 10))
        self.lbl_output_info.pack(side=tk.BOTTOM, pady=10)

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.jfif")])
        if file_path:
            # 1. Đo dung lượng ảnh Raw
            pil_img_raw = Image.open(file_path).convert("RGB")
            self.RAW_image_cv = np.array(pil_img_raw)
            raw_elements = pil_img_raw.width * pil_img_raw.height * 3
            self.raw_size_kb = raw_elements / 1024.0 
            
            # 2. Đo dung lượng ảnh Input (sau khi thu nhỏ)
            pil_img_input = pil_img_raw.copy()
            pil_img_input.thumbnail((320, 320), Image.Resampling.LANCZOS)
            self.INPUT_image_cv = np.array(pil_img_input)
            self.input_elements = pil_img_input.width * pil_img_input.height * 3
            self.input_size_kb = self.input_elements / 1024.0 
            
            self.display_image(self.RAW_image_cv, target="raw")
            self.lbl_raw_info.config(text=f"{pil_img_raw.width}x{pil_img_raw.height} | {self.raw_size_kb:.2f} KB\nMa trận: {raw_elements:,} số")

            self.display_image(self.INPUT_image_cv, target="input")
            self.lbl_input_info.config(text=f"{pil_img_input.width}x{pil_img_input.height} | {self.input_size_kb:.2f} KB\nMa trận: {self.input_elements:,} số")
            
            self.PROCESSED_image_cv = self.INPUT_image_cv.copy()
            self.display_image(self.PROCESSED_image_cv, target="output")
            self.lbl_output_info.config(text="Chưa xử lý")

    def display_image(self, img_array, target="input"):
        if img_array is None: return
        h, w, _ = img_array.shape
        pil_img = Image.fromarray(np.uint8(img_array))
        
        screen_height = self.root.winfo_screenheight()
        app_height = int(screen_height * 0.75)
        new_h = int(app_height * 0.45) 
        ratio = new_h / h
        new_w = int(w * ratio)
        pil_img_resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        tk_img = ImageTk.PhotoImage(pil_img_resized)
        
        if target == "raw":
            self.lbl_raw_img.config(image=tk_img)
            self.lbl_raw_img.image = tk_img
        elif target == "input":
            self.lbl_input_img.config(image=tk_img)
            self.lbl_input_img.image = tk_img
        elif target == "output":
            self.lbl_output_img.config(image=tk_img)
            self.lbl_output_img.image = tk_img

    # =========================================================
    # CHỨC NĂNG 1: XOAY ẢNH
    # =========================================================
# LOGIC CHUNG: 
    def rotate_image(self, *args):
        if self.INPUT_image_cv is None: return
        
        mode = self.rot_mode.get()
        if mode == "2D":
            ax, ay, az = 0.0, 0.0, self.angle_2d_z.get()
        else:
            try:
                ax, ay, az = float(self.angle_3d_x.get()), float(self.angle_3d_y.get()), float(self.angle_3d_z.get())
            except ValueError:
                messagebox.showerror("Lỗi", "Vui lòng nhập số hợp lệ cho các góc 3D!")
                return

        camera_distance, scale = 1000.0, 1.0
        h, w, _ = self.INPUT_image_cv.shape
        img = Image.fromarray(self.INPUT_image_cv).convert("RGB")

        corners_3d = np.array([
            [-w / 2, -h / 2, 0], 
            [ w / 2, -h / 2, 0], 
            [ w / 2,  h / 2, 0], 
            [-w / 2,  h / 2, 0]
        ], dtype=np.float64)

        R = rotation_matrix_z(az) @ rotation_matrix_y(ay) @ rotation_matrix_x(ax)
        rotated = corners_3d @ R.T
        rotated[:, 2] += camera_distance
        rotated[:, 2] = np.maximum(rotated[:, 2], 1e-6)
        print("MA TRẬN QUAY KHÔNG GIAN 2D/3D (R):")
        print(np.round(R, 4))
        print("TỌA ĐỘ 4 GÓC SAU KHI BIẾN ĐỔI")
        print(np.round(rotated, 4))
        
        f = camera_distance * scale
        projected = rotated[:, :2] * (f / rotated[:, 2][:, None])

        min_x, max_x = projected[:, 0].min(), projected[:, 0].max()
        min_y, max_y = projected[:, 1].min(), projected[:, 1].max()

        out_w, out_h = int(math.ceil(max_x - min_x + 1)), int(math.ceil(max_y - min_y + 1))
        projected[:, 0] -= min_x
        projected[:, 1] -= min_y

        dst_pts = projected.astype(np.float64)
        src_pts = np.array([
            [0, 0], 
            [w - 1, 0], 
            [w - 1, h - 1], 
            [0, h - 1]
        ], dtype=np.float64)

        H = compute_homography(src_pts, dst_pts)
        coeffs = pil_perspective_coeffs_from_homography(H)

        warped = img.transform(
            (out_w, out_h), Image.Transform.PERSPECTIVE, coeffs,
            resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0)
        )

        res = np.array(warped)
        self.PROCESSED_image_cv = res
        self.display_image(res, target="output")
        
        # Đếm số phần tử của ảnh sau khi xoay và quy ra KB
        out_elements = res.size
        theoretical_kb = out_elements / 1024.0
        self.lbl_output_info.config(text=f"{out_w}x{out_h} | {theoretical_kb:.2f} KB \nGivens 3D/2D: {out_elements:,} số")

    # =========================================================
    # CHỨC NĂNG 2: NÉN/KHỬ NHIỄU BẰNG QR 
    # =========================================================
    @staticmethod
    @jit(nopython=True)
#HÀM TÁCH MA TRẬN INPUT THÀNH MA TRẬN Q, R 
    def givens_qr(A):   #định nghĩa hàm nhận đầu hàm là một biến A(ma trận gốc là A kích thước 8x8)
        m, n = A.shape  #trích xuất hàng A gắn cho m(8 hàng), cột A gắn cho biến n (8 cột)
        Q = np.eye(m)   #tạo ma trận đơn vị Q
        R = A.copy()    #tạo một ma trận R sao chép từ A để xử lý
        for j in range(min(m, n)):                      # chạy vòng lặp trong phạm vi cột j = min(m,n) 2 số m,n này nào nhỏ hơn thì chạy tới số đó ví dụ m=3 n=5 thì j chạy 3 lần (vì lúc nào bắt đầu cũng từ 0 => 1,2 vậy suy ra là 3 lần)
            for i in range(m - 1, j, -1):               # chạy vòng lặp trong phạm vi hàng i bắt đầu từ hàng dưới (m-1), bước nhảy (-1), kết thúc TRƯỚC KHI tới j, ví dụ cho ma trận 5x3 m=5, n=3 thì j bắt đầu chạy từ 0 nến i sẽ chạy (bước -1) từ 4,3,2,1
                if R[i, j] != 0:                        # nếu phần từ dưới đường chéo chỉnh khác 0 thì mới thực hiện tính toán bên dưới còn = 0 thì bỏ qua luôn
                    a, b = R[i-1, j], R[i, j]           # gán biến a là giá trị CỘT j HÀNG TRÊN (i-1), biến b là giá trị CỘT j HÀNG DƯỚI (i) vì vòng lặp đang thực hiện từ j tăng lên từ 0,1,2,3...min(n,m) và hàng i từ dưới lên m-1....,3,2,1
                    r = np.hypot(a, b)                  # tinh cạnh huyền r, np.hypot: hàm tính cạnh huyền của một tam giác vuông
                    c_givens, s_givens = a / r, b / r   # Tính và gán vào biến (costheta), s_givens(sintheta)
                    
                    R_i_minus_1, R_i = R[i-1, j:].copy(), R[i, j:].copy()   # tạo biến giá trị hàng trên (R_i_minus_1) sao chép giá trị tại vị trí hàng trên (i-1, j) của R gốc, tương tự hàng dưới (R_i)
                    R[i-1, j:] = c_givens * R_i_minus_1 + s_givens * R_i    # tính giá trị hàng trên mới 
                    R[i, j:] = -s_givens * R_i_minus_1 + c_givens * R_i     # tính giá trị hàng dưới mới (có dấu : nghĩa là tính cho cả hàng i nghĩa là từ cột j đến hết)
                    R[i, j] = 0.0                                           # ép về 0 để tránh sai số 0,000001 sau khi tính chỉ ép giá trị tại ô i,j về 0 chứ không phải cả hàng i như trên
                    
                    # biến đổi ma trận Q thành ma trân chuyển vị của ma trận Givens tức là:
                    # G = [c s    chuyển thành Q=G^T = [c -s
                    #     -s c]                         s  c]
                    Q_i_minus_1, Q_i = Q[:, i-1].copy(), Q[:, i].copy()
                    Q[:, i-1] = c_givens * Q_i_minus_1 + s_givens * Q_i
                    Q[:, i] = -s_givens * Q_i_minus_1 + c_givens * Q_i
        return Q, R

# HÀM THUẬT TOÁN XỬ LÝ NÉN/KHỬ NHIỄU ẢNH BẰNG CÁCH CHIA RA BLOCK 8X8 
    def process_blocks(self, img, mode, param): # img: biến chứa ảnh input, mode: biến chứa chế độ xử lý(1:nén, 2:khử nhiễu), param: tham số nhập từ UI (tỷ lệ %/ngưỡng)
        h, w, channels = img.shape  # gán bộ 3: chiều cao, chiều rộng, kênh màu(R,G,B) vào 3 biến h,w,channels
        block_size = 8              # thuật toán chia ra từng khối 8x8 để xử lý nên gán biến block_size = 8
        pad_h, pad_w = (block_size - h % block_size) % block_size, (block_size - w % block_size) % block_size   # bù chiều cao, chiều rộng nếu kích thước ảnh không chia hết cho 8, %: toán tử lấy phần dư, ví dụ: h=315 => h%block_size = 3 => (block_size - 3) = 5 => 5%8 dư 5 => bù thêm 5, nếu ban đầu h,w chia hết thì sau khi tính sẽ cho ra phần bù = 0
        img_padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge') #np.pad: hàm đắp viền của thư viện numpy, đắp viền cho đối tượng img, (0, pad_h): 0 là ko thêm gì ở trên cả, dưới đắp pad_h hàng tương tự với chiều rộng và kênh màu, mode='edge': tham số mode này khác với mode(nén/khử nhiễu) trong code của mình: nghĩa là đắp bằng cách copy màu ở pixel sát mép ảnh
        new_h, new_w, _ = img_padded.shape #cập nhật lại chiều cao, chiều rộng sau khi đắp, dấu "_" không cần đổi biến kênh màu
        output_padded = np.zeros_like(img_padded, dtype=np.float64) # tạo một mảng output(ma trận mới) có kích thước và hình dạng giống img_padded, dtype=np.float64: kiểu dữ liệu số thập phân lưu chính xác 15-17 chữ số tránh làm tròn mất nhiều dữ liệu
        R_collection = np.zeros_like(img_padded, dtype=np.float64) # tạo một ma trận R_collection để thu thập các giá trị từng điểm ảnh dùng cho vẽ biểu đồ chứng minh tính nén của thuật toán
        ##CHUNG: vòng lặp đi theo tuần tự: quét từ trái sang phải (cột j), sau đó mới quét từ trên xuống dưới (hàng i), với từng kênh màu R,G,B
        for c in range(channels):                                           # vòng lặp xử lý lần lượt 3 kênh màu: Red(c=0), Green(c=1), Blue(c=2)
            channel_data = img_padded[:, :, c].astype(np.float64)           # [:, :, c]: dấu ":" lấy hết chiều cao, rộng, với kênh màu c, .astype(np.float64): chuyển các con số màu(0-255) thành số thập phân để tính toán
            for i in range(0, new_h, block_size):                           # vòng lặp với hàng i đi từ trên xuống dưới vì mặc định gốc tọa độ (0;0) là góc trên bên trái
                for j in range(0, new_w, block_size):                       # vòng lặp với cột j đi từ trái sang phải
                    block = channel_data[i:i+block_size, j:j+block_size]    # tạo biến block để chứa một mảng nhỏ 8x8 của ma trận channel_data, i : i + block_size nghĩa là lấy 8 hàng liên tiếp tính từ vị trí i 
                    Q, R = self.givens_qr(block)                            # self. gọi hàm trong cùng 1 class, ở đây gọi hàm givens_qr, xử lý tham số đầu vào (input) lầ mảng "block" đc đưa vào biến A ở hàm givens_qr

                    # np.percentile: thực hiện 3 bước: sắp xếp số từ nhỏ tới lớn, chia ra thành 100 phần bằng nhau, chọn ra số thứ 100 - param (param là tỉ lệ % giữ lại ảnh nén) và gán số đó cho biến thresold
                    # np.abs(R): trị tuyệt đối các số trong ma trận R, vì -50 cũng là một số mang chi tiết chính của ảnh nên vẫn cần giữ lại
                    # R[np.abs(R) < threshold] = 0: kiểm tra từng ô trong ma trận R nếu nhỏ hơn ngưỡng thresold thì gán bằng 0
                    if mode == 1: 
                        threshold = np.percentile(np.abs(R), 100 - param)   
                        R[np.abs(R) < threshold] = 0 
                        
                    # Ngưỡng ở mode khử nhiễu dùng độ lệch chuẩn để lọc các điểm có độ lệch khỏi mức trung bình trong ngưỡng mình đặt (param)
                    # chỉ tính độ lệch chuẩn ở nửa ma trận tam giác trên R (upper_R) vì ở dưới các số đều bằng 0 nên nếu đưa vào tính thì sẽ xảy ra sai số
                    # np.triu_indices(block_size): lấy tọa độ của nửa tam giác trên
                    # np.std(): tính độ lệch chuẩn
                    elif mode == 2: 
                        upper_R = R[np.triu_indices(block_size)]
                        threshold = param * np.std(upper_R) 
                        R[np.abs(R) < threshold] = 0 
                    
                    R_collection[i:i+block_size, j:j+block_size, c] = R   # Lưu lại ma trận R đã bị cắt ngưỡng
                    output_padded[i:i+block_size, j:j+block_size, c] = np.dot(Q, R) # phục hồi ảnh: lấy ma trận Q nhân ma trận R đã nén/khử nhiễu cho ra ảnh mới
        print("MA TRẬN Q_final")
        print(np.round(Q, 4))
        print("MA TRẬN R_final")
        print(np.round(R, 4))
        print("MA TRẬN KHÔI PHỤC A = Q_final @ R_final")
        print(np.round(np.dot(Q, R), 4))
        
        # np.clip(..., 0, 255): ép về dải màu chuẩn nếu trong quá trình tính toán bị lố
        # output_padded[:h, :w, :] xóa bỏ phần đắp vô ban nãy (láy toàn bộ chiều cao từ 0 tới h thôi, không phải tới pad_h)
        # .astype(np.uint8): chuyển số thập phân float64 về số nguyên unit8
        final_img = np.clip(output_padded[:h, :w, :], 0, 255).astype(np.uint8)
        R_final = R_collection[:h, :w, :] # bỏ phần đắp viền
        return final_img, R_final

#hàm tương tác với UI để gọi ra các hàm xử lý tương ứng với từng chức năng    
    def process_advanced_mode(self):
        
        if self.INPUT_image_cv is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng nạp ảnh trước!")
            return
        mode = self.mode_var.get()
        if mode == 0:
            messagebox.showinfo("Thông báo", "Vui lòng chọn một chế độ xử lý.")
            return

        img_working = self.INPUT_image_cv.copy()                                              # sao chép ảnh input để bắt đầu xử lý, không thưc hiện trên chính ảnh input 
        if mode == 1:
            percent = float(self.compression_var.get())                                       # lấy tỉ lệ % giữ lại từ UI
            self.PROCESSED_image_cv, self.R_matrix = self.process_blocks(img_working, mode=1, param=percent)          
       
        # Tương tự với mode == 1
        elif mode == 2:
            thresh_val = float(self.denoise_thresh.get())
            self.PROCESSED_image_cv, self.R_matrix = self.process_blocks(img_working, mode=2, param=thresh_val)

        self.out_elements = np.count_nonzero(self.R_matrix)
        h, w, _ = self.PROCESSED_image_cv.shape
        theoretical_kb = self.out_elements / 1024.0
        self.lbl_output_info.config(
            text=f"{w}x{h} | Dữ liệu lý thuyết: {theoretical_kb:.2f} KB \nMa trận: {self.out_elements:,} số")
        self.display_image(self.PROCESSED_image_cv, target="output")
        self.show_proof(img_working, self.PROCESSED_image_cv, self.R_matrix, mode) 

# Hàm tạo cửa sổ biểu đồ chứng minh thuật toán hoạt động
    def show_proof(self, original, processed, R_matrix, mode):
        
        # 1. Tính PSNR (Chỉ số chất lượng)
        mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2) #chỉ số nhiễu/sai số, đo lường độ lệch của những giá trị sau khi nén/khử nhiễu so với trước khi nén
        psnr_val = 20 * math.log10(255.0 / math.sqrt(mse)) #thang đo cho chuẩn nén/khử nhiễu ảnh
        
        # 2. Tạo Ảnh sai số (Error Map)
        error_map = np.abs(original.astype(np.float64) - processed.astype(np.float64))
        error_map_display = np.clip(error_map, 0, 255).astype(np.uint8) 
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        if mode == 1:
            # CHẾ ĐỘ NÉN: Toán học Sparsity
            total_elements = R_matrix.size
            non_zeros = np.count_nonzero(R_matrix)
            zeros_count = total_elements - non_zeros
            
            sparsity = (zeros_count / total_elements) * 100
            cr = total_elements / non_zeros if non_zeros > 0 else 0
            
            title_str = f"BÁO CÁO NÉN ẢNH\nPSNR: {psnr_val:.2f} dB | Độ thưa: {sparsity:.2f}% | Tỷ lệ nén: {cr:.2f} lần"
            error_title = "Ảnh Sai Số (Phần tử đã bỏ)"
            
            # KHUNG 3: BIỂU ĐỒ HISTOGRAM CỦA R
            ax3.set_title("Phân bố Ma trận R")
            flat_R = np.abs(R_matrix.flatten())
            surviving_R = flat_R[flat_R > 0]
            ax3.hist(surviving_R, bins=50, color='#2196F3', log=True, edgecolor='black')
            ax3.set_xlabel("Trị tuyệt đối các giá trị trong R")
            ax3.set_ylabel("Tần số")

        else:
            # CHẾ ĐỘ KHỬ NHIỄU: Độ lệch chuẩn
            std = np.std(error_map)
            title_str = f"BÁO CÁO KHỬ NHIỄU\nPSNR: {psnr_val:.2f} dB | Độ lệch chuẩn nhiễu đã bóc: {std:.2f}"
            error_title = "Ảnh Sai Số (Nhiễu đã bóc tách)"
            
            # KHUNG 3: ĐỒ THỊ DAO ĐỘNG TÍN HIỆU
            ax3.set_title("Đồ thị Phần dư (Ảnh Gốc - Ảnh Lọc)")
            row_idx = original.shape[0] // 2
            y_original = original[row_idx, :, 0].astype(float)
            y_processed = processed[row_idx, :, 0].astype(float)
            residual = y_original - y_processed
            x_axis = np.arange(len(residual))
            ax3.axhline(y=0, color='black', linestyle='--', linewidth=1.5, label='Mốc 0 (Không mất dữ liệu)')
            ax3.plot(x_axis, residual, label='Nhiễu', color='#E91E63', linewidth=1.2)
            ax3.legend(loc="upper right")
            ax3.set_xlabel("Vị trí Pixel")
            ax3.set_ylabel("Cường độ sáng bị khử")

        fig.suptitle(title_str, fontsize=14, fontweight='bold', color='#800000')
        
        ax1.set_title("Ảnh Sau Xử Lý")
        ax1.imshow(processed)
        ax1.axis('off')
        
        ax2.set_title(error_title)
        ax2.imshow(error_map_display)
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
# Hàm lưu ảnh  đã xử lý
    def save_image(self):
        if self.PROCESSED_image_cv is None:
            messagebox.showwarning("Lỗi", "Không có ảnh kết quả để lưu!")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png"), ("BMP files", "*.bmp")])
        if file_path:
            Image.fromarray(self.PROCESSED_image_cv).save(file_path)
            messagebox.showinfo("Thành công", f"Đã lưu ảnh Output chính xác tại:\n{file_path}")

if __name__ == "__main__":
    root = tk.Tk()
    app = GivensImageApp(root)
    root.mainloop()