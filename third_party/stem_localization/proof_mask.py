import os
import cv2
import numpy as np

def apply_mask_to_image(original_img, mask_img, output_color=(0, 255, 0)):
    """
    将mask应用到原图上，将mask的白色区域转换为指定颜色（默认红色）
    
    参数:
        original_img: 原图（BGR格式）
        mask_img: 分割图（单通道或BGR格式）
        output_color: 要应用的颜色（BGR格式，默认红色）
    
    返回:
        处理后的图像
    """
    # 确保mask是单通道
    if len(mask_img.shape) == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    
    # 二值化mask（白色区域）
    _, binary_mask = cv2.threshold(mask_img, 200, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建新的mask（全黑）
    new_mask = np.zeros_like(binary_mask)
    
    # 创建彩色mask
    colored_mask = np.zeros_like(original_img)
    colored_mask[:] = output_color
    
    # 遍历所有轮廓，计算中心点并在新mask上标记
    # ours
    for contour in contours:
        # 计算轮廓的矩并找到中心点
        M = cv2.moments(contour)
        if M["m00"] != 0:  # 防止除以0
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

                    
            import random
            offset_x = random.randint(-10, 10)
            offset_y = random.randint(-10, 10)
            cX += offset_x
            cY += offset_y
            
            # 在新mask上标记中心点（可以修改为圆形或其他形状）
            # new_mask[cY, cX] = 255  # 单点
            # 或者画一个小圆（半径5像素）：
            cv2.circle(new_mask, (cX, cY), 4, 255, -1)

    # # others
    # triangle_size = 5  # 控制三角形的大小
    
    # for contour in contours:
    #     # 计算轮廓的矩并找到中心点
    #     M = cv2.moments(contour)
    #     if M["m00"] != 0:  # 防止除以0
    #         cX = int(M["m10"] / M["m00"])
    #         cY = int(M["m01"] / M["m00"])
        
            # import random
            # offset_x = random.randint(-5, 5)
            # offset_y = random.randint(-5, 5)
            # cX += offset_x
            # cY += offset_y
            
    #         # 定义三角形的三个顶点（正三角形）
    #         pt1 = (cX, cY - triangle_size)  # 顶点
    #         pt2 = (cX - triangle_size, cY + triangle_size)  # 左下角
    #         pt3 = (cX + triangle_size, cY + triangle_size)  # 右下角
            
    #         # 构建三角形轮廓
    #         triangle_contour = np.array([pt1, pt2, pt3], dtype=np.int32)
            
    #         # 在新mask上绘制三角形（填充）
    #         cv2.drawContours(new_mask, [triangle_contour], -1, 255, -1)
    
    # 将新mask应用到原图
    result = original_img.copy()
    result[new_mask == 255] = colored_mask[new_mask == 255]

    
    return result

def find_corresponding_files(original_dir, mask_dir):
    """
    找到原图和分割图的对应文件对
    
    参数:
        original_dir: 原图文件夹路径（JPG格式）
        mask_dir: 分割图文件夹路径（PNG格式）
    
    返回:
        包含(原图路径, 分割图路径)元组的列表
    """
    # 获取文件列表（不包含扩展名）
    original_files = {os.path.splitext(f)[0]: f 
                     for f in os.listdir(original_dir) 
                     if f.lower().endswith('.jpg')}
    # import pdb;pdb.set_trace()
    mask_files = {os.path.splitext(f)[0]: f 
                 for f in os.listdir(mask_dir) 
                 if f.lower().endswith('.png')}
    
    # mask_files = {os.path.splitext(f)[0].split('_')[0]: os.path.join(mask_dir, f)
    #          for f in os.listdir(mask_dir) 
    #          if f.lower().endswith('.png')}
    
    # mask_files = {f.split('_')[0]: os.path.join(mask_dir, f)
    #          for f in os.listdir(mask_dir) 
    #          if f.lower().endswith('.png')}
    
    
    # 找到共同的文件名（不包含扩展名）
    common_names = set(original_files.keys()) & set(mask_files.keys())
    
    # 创建对应文件对
    file_pairs = []
    for name in common_names:
        orig_path = os.path.join(original_dir, original_files[name])
        mask_path = os.path.join(mask_dir, mask_files[name])
        file_pairs.append((orig_path, mask_path, name + '.jpg'))  # 输出保持JPG格式
    
    return file_pairs

def process_images(original_dir, mask_dir, output_dir):
    """
    处理两个文件夹中的对应图像
    
    参数:
        original_dir: 原图文件夹路径（JPG）
        mask_dir: 分割图文件夹路径（PNG）
        output_dir: 输出文件夹路径
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取对应文件对
    file_pairs = find_corresponding_files(original_dir, mask_dir)
    
    if not file_pairs:
        print("警告：没有找到匹配的JPG和PNG文件对！")
        return
    
    # 处理每对图像
    for orig_path, mask_path, output_name in file_pairs:
        output_path = os.path.join(output_dir, output_name)
        
        original_img = cv2.imread(orig_path)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)  # 保留PNG的alpha通道
        
        if original_img is None:
            print(f"无法读取原图: {orig_path}")
            continue
        if mask_img is None:
            print(f"无法读取分割图: {mask_path}")
            continue
        
        # 应用mask
        result_img = apply_mask_to_image(original_img, mask_img)
        
        # 保存结果
        cv2.imwrite(output_path, result_img)
        print(f"已处理: {os.path.basename(orig_path)} + {os.path.basename(mask_path)} -> {output_name}")


if __name__ == "__main__":
    # 设置路径（根据实际情况修改）
    original_images_dir = '/home/c515/zys/Real-Time-Crop-Recognition-and-Stem-Localization/test/CWF/ours'  # 原图文件夹
    mask_images_dir = '/home/c515/zys/Real-Time-Crop-Recognition-and-Stem-Localization/test/CWF/stem'          # 分割图文件夹
    output_dir = '/home/c515/zys/Real-Time-Crop-Recognition-and-Stem-Localization/test/CWF/final'                    # 输出文件夹
    
    # 处理图像
    process_images(original_images_dir, mask_images_dir, output_dir)
