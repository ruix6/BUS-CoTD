import tkinter as tk
from tkinter import ttk, messagebox, Toplevel
from PIL import Image, ImageTk
import pandas as pd
import os
import random
import time
import datetime
import glob
import pickle

def get_cache_filename(mode):
    return f"survey_progress_{mode}.pkl"

class MedicalSurveyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("乳腺超声辅助诊断调查")
        self.root.geometry("1200x800")
        
        # Data loading
        self.valid_patients = []
        self.tasks = []
        self.current_task_index = -1
        self.start_time = 0
        self.timer_paused = False
        self.results = []
        self.current_mode = None # 'independent' or 'assisted'
        
        # Load data
        self.load_data()
        
        # UI Setup
        self.setup_start_screen()
        
    def load_data(self):
        try:
            df = pd.read_excel('questionnaire.xlsx')
            # Check columns
            required_cols = ['id', 'original', 'detection', 'answer']
            if not all(col in df.columns for col in required_cols):
                messagebox.showerror("错误", f"Excel缺少必要的列: {required_cols}")
                self.root.destroy()
                return

            all_patients = df.to_dict('records')
            
            # Filter valid patients (check if folders exist)
            self.valid_patients = []
            for p in all_patients:
                # Fix paths if necessary
                # If original path points to detection folder, try to fix it
                if 'detection' in str(p['original']):
                    fixed_path = str(p['original']).replace('detection', 'image')
                    # Verify if fixed path exists
                    if os.path.exists(fixed_path):
                        p['original'] = fixed_path
                
                # Verify paths
                if os.path.exists(p['original']) and os.path.exists(p['detection']):
                    self.valid_patients.append(p)
                else:
                    print(f"Skipping patient {p['id']}: Paths not found. Orig: {p['original']}, Det: {p['detection']}")
            
            if len(self.valid_patients) < 50:
                print(f"Warning: Only found {len(self.valid_patients)} valid patients out of {len(all_patients)}")
            else:
                print(f"Successfully loaded {len(self.valid_patients)} patients.")
            
        except Exception as e:
            messagebox.showerror("错误", f"读取数据失败: {str(e)}")
            self.root.destroy()

    def generate_tasks(self, mode):
        self.tasks = []
        for p in self.valid_patients:
            self.tasks.append({
                'patient': p,
                'mode': mode
            })
        random.shuffle(self.tasks)

    def save_progress(self):
        try:
            if not self.current_mode:
                return

            state = {
                'tasks': self.tasks,
                'current_task_index': self.current_task_index,
                'results': self.results,
                'timestamp': time.time()
            }
            cache_file = get_cache_filename(self.current_mode)
            with open(cache_file, 'wb') as f:
                pickle.dump(state, f)
            messagebox.showinfo("成功", "进度已保存，程序将退出")
            self.root.destroy()
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}")

    def load_progress(self, mode):
        try:
            cache_file = get_cache_filename(mode)
            if not os.path.exists(cache_file):
                return False
                
            with open(cache_file, 'rb') as f:
                state = pickle.load(f)
                
            self.tasks = state['tasks']
            self.current_task_index = state['current_task_index']
            self.results = state['results']
            return True
        except Exception as e:
            messagebox.showerror("错误", f"读取进度失败: {str(e)}")
            return False

    def start_survey(self, mode, resume=False):
        self.current_mode = mode
        if resume:
            if self.load_progress(mode):
                self.setup_main_ui()
                self.load_current_task()
            else:
                messagebox.showerror("错误", "无法加载进度，将开始新任务")
                self.generate_tasks(mode)
                self.current_task_index = 0
                self.results = []
                self.setup_main_ui()
                self.load_current_task()
        else:
            self.generate_tasks(mode)
            self.current_task_index = 0
            self.results = []
            self.setup_main_ui()
            self.load_current_task()

    def setup_start_screen(self):
        self.clear_window()
        frame = ttk.Frame(self.root)
        frame.pack(expand=True)
        
        ttk.Label(frame, text="乳腺超声辅助诊断调查研究", font=("Arial", 24)).pack(pady=20)
        ttk.Label(frame, text=f"共有 {len(self.valid_patients)} 例病例", font=("Arial", 14)).pack(pady=10)
        
        # Independent Mode Frame
        ind_frame = ttk.LabelFrame(frame, text="独立阅片模式 (Independent)", padding=10)
        ind_frame.pack(pady=10, fill='x', padx=20)
        
        if os.path.exists(get_cache_filename('independent')):
            ttk.Button(ind_frame, text="继续独立阅片", command=lambda: self.start_survey('independent', resume=True)).pack(side='left', padx=10)
            ttk.Button(ind_frame, text="重新开始独立阅片", command=lambda: self.start_survey('independent', resume=False)).pack(side='left', padx=10)
        else:
            ttk.Button(ind_frame, text="开始独立阅片", command=lambda: self.start_survey('independent', resume=False)).pack(fill='x')

        # Assisted Mode Frame
        ast_frame = ttk.LabelFrame(frame, text="辅助阅片模式 (Assisted)", padding=10)
        ast_frame.pack(pady=10, fill='x', padx=20)

        if os.path.exists(get_cache_filename('assisted')):
            ttk.Button(ast_frame, text="继续辅助阅片", command=lambda: self.start_survey('assisted', resume=True)).pack(side='left', padx=10)
            ttk.Button(ast_frame, text="重新开始辅助阅片", command=lambda: self.start_survey('assisted', resume=False)).pack(side='left', padx=10)
        else:
            ttk.Button(ast_frame, text="开始辅助阅片", command=lambda: self.start_survey('assisted', resume=False)).pack(fill='x')


    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    def start_survey_old(self):
        self.current_task_index = 0
        self.setup_main_ui()
        self.load_current_task()

    def setup_main_ui(self):
        self.clear_window()
        
        # Top Bar
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill='x')
        
        self.progress_label = ttk.Label(top_frame, text="", font=("Arial", 12))
        self.progress_label.pack(side='left', padx=10)

        self.id_label = ttk.Label(top_frame, text="", font=("Arial", 12, "bold"))
        self.id_label.pack(side='left', padx=10)
        
        self.timer_label = ttk.Label(top_frame, text="耗时: 0.0s", font=("Arial", 12), foreground="red")
        self.timer_label.pack(side='right')
        
        # Content Area
        self.content_frame = ttk.Frame(self.root, padding=10)
        self.content_frame.pack(expand=True, fill='both')
        
        # Left: Images (Grid)
        self.image_frame = ttk.Frame(self.content_frame)
        self.image_frame.pack(side='left', expand=True, fill='both')
        
        right_panel = ttk.Frame(self.content_frame)
        right_panel.pack(side='right', fill='y', padx=(10, 0))

        self.control_canvas = tk.Canvas(right_panel, width=360, highlightthickness=0)
        control_scrollbar = ttk.Scrollbar(right_panel, orient='vertical', command=self.control_canvas.yview)
        self.control_canvas.configure(yscrollcommand=control_scrollbar.set)
        control_scrollbar.pack(side='right', fill='y')
        self.control_canvas.pack(side='left', fill='y')

        self.control_frame = ttk.Frame(self.control_canvas, width=340)
        control_window = self.control_canvas.create_window((0, 0), window=self.control_frame, anchor='nw')

        def sync_control_scrollregion(event):
            self.control_canvas.configure(scrollregion=self.control_canvas.bbox("all"))

        def sync_control_width(event):
            self.control_canvas.itemconfigure(control_window, width=event.width)

        def on_control_mousewheel(event):
            self.control_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.control_frame.bind("<Configure>", sync_control_scrollregion)
        self.control_canvas.bind("<Configure>", sync_control_width)
        self.control_canvas.bind("<Enter>", lambda e: self.control_canvas.bind_all("<MouseWheel>", on_control_mousewheel))
        self.control_canvas.bind("<Leave>", lambda e: self.control_canvas.unbind_all("<MouseWheel>"))
        
        # Controls in Right Panel
        self.birads_frame = ttk.LabelFrame(self.control_frame, text="BI-RADS 评分", padding=10)
        self.birads_frame.pack(fill='x', pady=10)
        
        self.birads_var = tk.StringVar()
        birads_options = ["2或3", "4A", "4B", "4C", "5"]
        for option in birads_options:
            ttk.Radiobutton(self.birads_frame, text=option, variable=self.birads_var, value=option).pack(anchor='w', pady=2)

        self.diagnosis_frame = ttk.LabelFrame(self.control_frame, text="诊断结果", padding=10)
        self.diagnosis_frame.pack(fill='x', pady=10)
        
        self.diagnosis_var = tk.StringVar()
        ttk.Radiobutton(self.diagnosis_frame, text="良性 (Benign)", variable=self.diagnosis_var, value="benign").pack(anchor='w', pady=5)
        ttk.Radiobutton(self.diagnosis_frame, text="恶性 (Malignant)", variable=self.diagnosis_var, value="malignant").pack(anchor='w', pady=5)
        
        self.submit_btn = ttk.Button(self.control_frame, text="提交诊断", command=self.submit_diagnosis)
        self.submit_btn.pack(pady=20, fill='x')
        
        ttk.Button(self.control_frame, text="暂停并保存", command=self.save_progress).pack(pady=10, fill='x')
        
        # AI Answer Area (Hidden by default)
        self.ai_frame = ttk.LabelFrame(self.control_frame, text="AI模型辅助信息", padding=10)
        self.ai_text = tk.Text(self.ai_frame, wrap='word', height=10, width=40, font=("Arial", 14))
        self.ai_text.pack(fill='both', expand=True)
        # Pack this later if needed
        
        # Timer update
        self.update_timer()

    def update_timer(self):
        if self.start_time > 0 and not self.timer_paused:
            elapsed = time.time() - self.start_time
            self.timer_label.config(text=f"耗时: {elapsed:.1f}s")
        self.root.after(100, self.update_timer)

    def load_current_task(self):
        if self.current_task_index >= len(self.tasks):
            self.finish_survey()
            return
            
        task = self.tasks[self.current_task_index]
        self.start_time = time.time()
        self.timer_paused = False
        self.diagnosis_var.set("") # Reset selection
        self.birads_var.set("") # Reset BI-RADS selection
        
        # Update Progress
        self.progress_label.config(text=f"剩余阅片数量: {len(self.tasks) - self.current_task_index}/{len(self.tasks)}")
        self.id_label.config(text=f"ID: {task['patient']['id']}")
        
        # Clear images
        for widget in self.image_frame.winfo_children():
            widget.destroy()
            
        # Load Images
        if task['mode'] == 'independent':
            img_path = task['patient']['original']
            self.ai_frame.pack_forget() # Hide AI info
        else:
            img_path = task['patient']['detection']
            self.ai_frame.pack(fill='x', pady=10, after=self.diagnosis_frame) # Show AI info
            self.ai_text.config(state='normal')
            self.ai_text.delete('1.0', 'end')
            
            answer_text = str(task['patient']['answer'])
            if answer_text.lower() == 'nan':
                answer_text = "暂无AI描述"
                
            self.ai_text.insert('1.0', answer_text)
            self.ai_text.config(state='disabled')
            
        self.display_images(img_path)

    def display_images(self, folder_path):
        # Find images
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            
        if not image_files:
            ttk.Label(self.image_frame, text="未找到图片").pack()
            return
            
        # Grid layout (2x2 max)
        for i, img_file in enumerate(image_files[:4]):
            try:
                pil_img = Image.open(img_file)
                # Thumbnail
                pil_img.thumbnail((400, 400))
                tk_img = ImageTk.PhotoImage(pil_img)
                
                lbl = ttk.Label(self.image_frame, image=tk_img)
                lbl.image = tk_img # Keep reference
                lbl.grid(row=i//2, column=i%2, padx=5, pady=5)
                
                # Click to expand
                lbl.bind('<Button-1>', lambda e, path=img_file: self.expand_image(path))
            except Exception as e:
                print(f"Error loading image {img_file}: {e}")

    def expand_image(self, image_path):
        top = Toplevel(self.root)
        top.title("查看大图")
        top.geometry("800x800")
        
        try:
            pil_img = Image.open(image_path)
            
            # Resize to fit screen if too big, but keep aspect ratio
            screen_width = self.root.winfo_screenwidth() - 100
            screen_height = self.root.winfo_screenheight() - 100
            
            img_w, img_h = pil_img.size
            ratio = min(screen_width/img_w, screen_height/img_h)
            if ratio < 1:
                new_size = (int(img_w*ratio), int(img_h*ratio))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
                
            tk_img = ImageTk.PhotoImage(pil_img)
            lbl = ttk.Label(top, image=tk_img)
            lbl.image = tk_img
            lbl.pack(expand=True)
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片: {e}")

    def submit_diagnosis(self):
        birads = self.birads_var.get()
        if not birads:
            messagebox.showwarning("提示", "请选择BI-RADS评分")
            return

        diagnosis = self.diagnosis_var.get()
        if not diagnosis:
            messagebox.showwarning("提示", "请选择良性或恶性")
            return
            
        elapsed_time = time.time() - self.start_time
        self.timer_paused = True # Stop timer display
        
        task = self.tasks[self.current_task_index]
        
        result_entry = {
            'id': task['patient']['id'],
            'mode': task['mode'],
            'birads': birads,
            'diagnosis': diagnosis,
            'time_taken': round(elapsed_time, 2),
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        if task['mode'] == 'assisted':
            self.show_questionnaire(result_entry)
        else:
            self.results.append(result_entry)
            self.next_task()

    def show_questionnaire(self, result_entry):
        # Create a modal dialog for the questionnaire
        dialog = Toplevel(self.root)
        dialog.title("主观评估问卷")
        dialog.geometry("600x600")
        dialog.transient(self.root)
        dialog.grab_set()
        
        canvas = tk.Canvas(dialog)
        scrollbar = ttk.Scrollbar(dialog, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Add hint label
        ttk.Label(scrollable_frame, text="提示：1分为最低分（非常不符合/无用），5分为最高分（非常符合/有用）", 
                 font=("Arial", 12, "bold"), foreground="blue").pack(pady=10)

        questions = [
            "1. AI模型提供的描述是否正确或相关？",
            "2. AI模型提供的描述内容是否丰富？",
            "3. AI模型提供的描述内容是否有用？",
            "4. AI模型提供的描述是否能够帮助医生诊断？",
            "5. 您是否愿意使用该AI模型？"
        ]
        
        vars = []
        for i, q in enumerate(questions):
            q_frame = ttk.LabelFrame(scrollable_frame, text=q, padding=5)
            q_frame.pack(fill='x', padx=10, pady=5)
            
            var = tk.IntVar(value=0)
            vars.append(var)
            
            frame_radios = ttk.Frame(q_frame)
            frame_radios.pack()
            for score in range(1, 6):
                ttk.Radiobutton(frame_radios, text=str(score), variable=var, value=score).pack(side='left', padx=10)
        
        def submit_q():
            # Validate
            scores = [v.get() for v in vars]
            if 0 in scores:
                messagebox.showwarning("提示", "请回答所有问题")
                return
            
            # Add scores to result
            for i, score in enumerate(scores):
                result_entry[f'q{i+1}'] = score
            
            self.results.append(result_entry)
            dialog.destroy()
            self.next_task()
            
        ttk.Button(scrollable_frame, text="提交问卷", command=submit_q).pack(pady=20)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def next_task(self):
        self.current_task_index += 1
        self.load_current_task()

    def finish_survey(self):
        self.save_results()
        cache_file = get_cache_filename(self.current_mode)
        if os.path.exists(cache_file):
            try:
                os.remove(cache_file)
            except:
                pass
        self.clear_window()
        ttk.Label(self.root, text="感谢您的参与！\n阅片已结束。", font=("Arial", 24)).pack(expand=True)
        ttk.Button(self.root, text="退出", command=self.root.quit).pack(pady=20)

    def save_results(self):
        if not self.results:
            return
            
        filename = f"survey_results_{self.current_mode}_{int(time.time())}.csv"
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        messagebox.showinfo("完成", f"结果已保存至 {filename}")

if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalSurveyApp(root)
    root.mainloop()
