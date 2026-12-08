import torch
import torch.nn as nn
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import json
import time
from tqdm import tqdm
import logging
import warnings
from typing import Tuple, Optional, Dict, List
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
class ImageRestorationPredictor:
    """图像复原模型预测器 - 用于不完整到完整图像的复原"""
    def __init__(self, model_path: str, device: str = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.logger = self._setup_logging()
        self.model = self._load_model(model_path)
        self.img_size = 256
        self.logger.info(f"图像复原预测器初始化完成，设备: {self.device}")
        self.logger.info(f"模型加载自: {model_path}")
    def _setup_logging(self) -> logging.Logger:
        """设置日志系统"""
        logger = logging.getLogger('ImageRestorationPredictor')
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    def _load_model(self, model_path: str) -> nn.Module:
        """加载训练好的生成器模型"""
        class UNetDown(nn.Module):
            def __init__(self, in_channels, out_channels, normalize=True, dropout=0.0):
                super(UNetDown, self).__init__()
                layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False)]
                if normalize:
                    layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.LeakyReLU(0.2))
                if dropout:
                    layers.append(nn.Dropout(dropout))
                self.model = nn.Sequential(*layers)
            def forward(self, x):
                return self.model(x)
        class UNetUp(nn.Module):
            def __init__(self, in_channels, out_channels, dropout=0.0):
                super(UNetUp, self).__init__()
                layers = [
                    nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                ]
                if dropout:
                    layers.append(nn.Dropout(dropout))
                self.model = nn.Sequential(*layers)
            def forward(self, x, skip_input):
                x = self.model(x)
                x = torch.cat((x, skip_input), 1)
                return x
        class Generator(nn.Module):
            def __init__(self, in_channels=1, out_channels=1):
                super(Generator, self).__init__()
                self.down1 = UNetDown(in_channels, 64, normalize=False)
                self.down2 = UNetDown(64, 128)
                self.down3 = UNetDown(128, 256)
                self.down4 = UNetDown(256, 512)
                self.down5 = UNetDown(512, 512)
                self.down6 = UNetDown(512, 512)
                self.down7 = UNetDown(512, 512)
                self.down8 = UNetDown(512, 512, normalize=False)
                self.up1 = UNetUp(512, 512, dropout=0.5)
                self.up2 = UNetUp(1024, 512, dropout=0.5)
                self.up3 = UNetUp(1024, 512, dropout=0.5)
                self.up4 = UNetUp(1024, 512)
                self.up5 = UNetUp(1024, 256)
                self.up6 = UNetUp(512, 128)
                self.up7 = UNetUp(256, 64)
                self.final = nn.Sequential(
                    nn.Upsample(scale_factor=2),
                    nn.ZeroPad2d((1, 0, 1, 0)),
                    nn.Conv2d(128, out_channels, 4, padding=1),
                    nn.Tanh()
                )
            def forward(self, x):
                d1 = self.down1(x)
                d2 = self.down2(d1)
                d3 = self.down3(d2)
                d4 = self.down4(d3)
                d5 = self.down5(d4)
                d6 = self.down6(d5)
                d7 = self.down7(d6)
                d8 = self.down8(d7)
                u1 = self.up1(d8, d7)
                u2 = self.up2(u1, d6)
                u3 = self.up3(u2, d5)
                u4 = self.up4(u3, d4)
                u5 = self.up5(u4, d3)
                u6 = self.up6(u5, d2)
                u7 = self.up7(u6, d1)
                return self.final(u7)
        model = Generator(in_channels=1, out_channels=1)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict):
            if 'netG_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['netG_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        model.to(self.device)
        model.eval()
        return model
    def preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, Tuple[int, int], Image.Image]:
        """预处理输入图像"""
        original_img = Image.open(image_path).convert('L')
        original_size = original_img.size
        img_resized = original_img.resize((self.img_size, self.img_size))
        img_array = np.array(img_resized, dtype=np.float32) / 127.5 - 1.0
        img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        return img_tensor, original_size, original_img
    def postprocess_image(self, tensor: torch.Tensor, original_size: Tuple[int, int] = None) -> Image.Image:
        """后处理生成的图像张量"""
        img_array = tensor.squeeze().cpu().numpy()
        img_array = ((img_array + 1) * 127.5).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        if original_size:
            img = img.resize(original_size, Image.Resampling.LANCZOS)
        return img
    def find_corresponding_rgb_image(self, mask_path: str, rgb_dir: str) -> Optional[str]:
        """根据掩码图像路径查找对应的RGB图像"""
        mask_stem = Path(mask_path).stem
        possible_names = [
            f"{mask_stem}.jpg",
            f"{mask_stem}.JPG",
            f"{mask_stem}.jpeg",
            f"{mask_stem}.JPEG",
            f"{mask_stem}.png",
            f"{mask_stem}.PNG",
        ]
        suffixes_to_remove = ['_mask', '_incomplete', '_pred']
        for suffix in suffixes_to_remove:
            if mask_stem.endswith(suffix):
                base_name = mask_stem[:-len(suffix)]
                possible_names.extend([
                    f"{base_name}.jpg",
                    f"{base_name}.JPG",
                    f"{base_name}.jpeg",
                    f"{base_name}.JPEG",
                    f"{base_name}.png",
                    f"{base_name}.PNG",
                ])
        for rgb_name in possible_names:
            rgb_path = os.path.join(rgb_dir, rgb_name)
            if os.path.exists(rgb_path):
                self.logger.debug(f"找到对应的RGB图像: {rgb_path}")
                return rgb_path
        return None
    def create_rgb_fusion_figure(self, incomplete_img: np.ndarray, restored_img: np.ndarray, rgb_img: np.ndarray, save_path: str):
        """创建RGB融合图：原区域黄色，新增补全区域红色"""
        try:
            if rgb_img.shape[:2] != incomplete_img.shape[:2]:
                incomplete_img = cv2.resize(incomplete_img, (rgb_img.shape[1], rgb_img.shape[0]))
                restored_img = cv2.resize(restored_img, (rgb_img.shape[1], rgb_img.shape[0]))
            rgb_with_overlay = rgb_img.copy()
            incomplete_color = np.zeros_like(rgb_img)
            incomplete_color[:, :, 1] = incomplete_img
            restored_color = np.zeros_like(rgb_img)
            restored_color[:, :, 2] = restored_img
            alpha = 0.3
            rgb_with_overlay = cv2.addWeighted(rgb_with_overlay, 1, incomplete_color, alpha, 0)
            rgb_with_overlay = cv2.addWeighted(rgb_with_overlay, 1, restored_color, alpha, 0)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, rgb_with_overlay)
            self.logger.debug(f"RGB融合图已保存: {save_path}")
        except Exception as e:
            self.logger.error(f"创建RGB融合图失败: {str(e)}")
    def create_contour_comparison(self, incomplete_img: np.ndarray, restored_img: np.ndarray, rgb_img: np.ndarray, save_path: str):
        """创建轮廓对比图 - 红色为不完整轮廓，绿色为复原轮廓"""
        try:
            if rgb_img.shape[:2] != incomplete_img.shape[:2]:
                incomplete_img = cv2.resize(incomplete_img, (rgb_img.shape[1], rgb_img.shape[0]))
                restored_img = cv2.resize(restored_img, (rgb_img.shape[1], rgb_img.shape[0]))
            rgb_with_contours = rgb_img.copy()
            _, binary_incomplete = cv2.threshold(incomplete_img, 127, 255, cv2.THRESH_BINARY)
            _, binary_restored = cv2.threshold(restored_img, 127, 255, cv2.THRESH_BINARY)
            contours_incomplete, _ = cv2.findContours(binary_incomplete, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours_restored, _ = cv2.findContours(binary_restored, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours_incomplete) > 0:
                cv2.drawContours(rgb_with_contours, contours_incomplete, -1, (0, 0, 255), 2)
            if len(contours_restored) > 0:
                cv2.drawContours(rgb_with_contours, contours_restored, -1, (0, 255, 0), 2)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, rgb_with_contours)
            self.logger.debug(f"轮廓对比图已保存: {save_path}")
        except Exception as e:
            self.logger.error(f"创建轮廓对比图失败: {str(e)}")
    def predict_single(self, incomplete_image_path: str, rgb_image_path: str = None, save_dir: str = None, threshold: float = 0.5) -> Dict:
        """单张图像预测"""
        self.logger.info(f"开始预测: {incomplete_image_path}")
        try:
            input_tensor, original_size, incomplete_img = self.preprocess_image(incomplete_image_path)
            with torch.no_grad():
                output = self.model(input_tensor)
            restored_img = self.postprocess_image(output, original_size)
            restored_array = np.array(restored_img)
            binary_restored = (restored_array > threshold * 255).astype(np.uint8) * 255
            binary_restored_img = Image.fromarray(binary_restored)
            result_dict = {
                'incomplete_image': incomplete_img,
                'restored_image': restored_img,
                'binary_restored_image': binary_restored_img,
                'original_size': original_size,
                'incomplete_path': incomplete_image_path,
                'rgb_path': rgb_image_path,
            }
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                self._save_single_result(result_dict, save_dir)
            self.logger.info(f"预测完成: {incomplete_image_path}")
            return result_dict
        except Exception as e:
            self.logger.error(f"预测失败: {str(e)}")
            raise
    def _save_single_result(self, result_dict: Dict, save_dir: str):
        """保存单张图像预测结果"""
        filename = Path(result_dict['incomplete_path']).stem
        restored_path = os.path.join(save_dir, f"{filename}_restored.png")
        result_dict['restored_image'].save(restored_path)
        binary_path = os.path.join(save_dir, f"{filename}_binary.png")
        result_dict['binary_restored_image'].save(binary_path)
        incomplete_path = os.path.join(save_dir, f"{filename}_incomplete.png")
        result_dict['incomplete_image'].save(incomplete_path)
        if result_dict['rgb_path'] and os.path.exists(result_dict['rgb_path']):
            rgb_img = cv2.imread(result_dict['rgb_path'])
            if rgb_img is not None:
                incomplete_array = np.array(result_dict['incomplete_image'])
                restored_array = np.array(result_dict['restored_image'])
                rgb_fusion_path = os.path.join(save_dir, f"{filename}_rgb_fusion.png")
                self.create_rgb_fusion_figure(incomplete_array, restored_array, rgb_img, rgb_fusion_path)
                contour_comparison_path = os.path.join(save_dir, f"{filename}_contour_comparison.png")
                self.create_contour_comparison(incomplete_array, restored_array, rgb_img, contour_comparison_path)
                result_dict['rgb_fusion_path'] = rgb_fusion_path
                result_dict['contour_comparison_path'] = contour_comparison_path
        result_dict['saved_paths'] = {
            'restored': restored_path,
            'binary': binary_path,
            'incomplete': incomplete_path
        }
        self.logger.info(f"结果已保存到: {save_dir}")
    def predict_batch(self, incomplete_dir: str, rgb_dir: str = None, output_dir: str = "predictions", threshold: float = 0.5):
        """批量预测"""
        restored_dir = os.path.join(output_dir, 'restored_images')
        binary_dir = os.path.join(output_dir, 'binary_images')
        os.makedirs(restored_dir, exist_ok=True)
        os.makedirs(binary_dir, exist_ok=True)
        if rgb_dir:
            rgb_fusion_dir = os.path.join(output_dir, 'rgb_fusion')
            contour_comparison_dir = os.path.join(output_dir, 'contour_comparison')
            os.makedirs(rgb_fusion_dir, exist_ok=True)
            os.makedirs(contour_comparison_dir, exist_ok=True)
        summary_dir = os.path.join(output_dir, 'summary')
        os.makedirs(summary_dir, exist_ok=True)
        incomplete_paths = []
        for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']:
            incomplete_paths.extend(list(Path(incomplete_dir).glob(f'*{ext}')))
        if not incomplete_paths:
            self.logger.warning(f"在目录 {incomplete_dir} 中未找到图像文件")
            return
        self.logger.info(f"开始批量预测，共 {len(incomplete_paths)} 张图像")
        self.logger.info(f"不完整图像目录: {incomplete_dir}")
        if rgb_dir:
            self.logger.info(f"RGB图像目录: {rgb_dir}")
        self.logger.info(f"输出目录: {output_dir}")
        processed_count = 0
        rgb_not_found_count = 0
        errors_count = 0
        for incomplete_path in tqdm(incomplete_paths, desc='批量预测'):
            try:
                rgb_path = None
                if rgb_dir:
                    rgb_path = self.find_corresponding_rgb_image(str(incomplete_path), rgb_dir)
                    if rgb_path is None:
                        self.logger.warning(f"未找到对应的RGB图像: {incomplete_path.name}")
                        rgb_not_found_count += 1
                result = self.predict_single(
                    incomplete_image_path=str(incomplete_path),
                    rgb_image_path=rgb_path,
                    save_dir=None,
                    threshold=threshold
                )
                filename = incomplete_path.stem
                restored_path = os.path.join(restored_dir, f"{filename}_restored.png")
                result['restored_image'].save(restored_path)
                binary_path = os.path.join(binary_dir, f"{filename}_binary.png")
                result['binary_restored_image'].save(binary_path)
                incomplete_save_path = os.path.join(restored_dir, f"{filename}_incomplete.png")
                result['incomplete_image'].save(incomplete_save_path)
                if rgb_path and os.path.exists(rgb_path):
                    rgb_img = cv2.imread(rgb_path)
                    if rgb_img is not None:
                        incomplete_array = np.array(result['incomplete_image'])
                        restored_array = np.array(result['restored_image'])
                        rgb_fusion_path = os.path.join(rgb_fusion_dir, f"{filename}_rgb_fusion.png")
                        self.create_rgb_fusion_figure(incomplete_array, restored_array, rgb_img, rgb_fusion_path)
                        contour_comparison_path = os.path.join(contour_comparison_dir, f"{filename}_contour_comparison.png")
                        self.create_contour_comparison(incomplete_array, restored_array, rgb_img, contour_comparison_path)
                        result['rgb_fusion_path'] = rgb_fusion_path
                        result['contour_comparison_path'] = contour_comparison_path
                processed_count += 1
            except Exception as e:
                self.logger.error(f"处理图像 {incomplete_path} 时出错: {str(e)}")
                errors_count += 1
                continue
        self._generate_summary(
            output_dir,
            processed_count,
            rgb_not_found_count,
            errors_count,
            len(incomplete_paths),
            rgb_dir is not None
        )
        self.logger.info(f"批量预测完成！结果保存在: {output_dir}")
    def _generate_summary(self, output_dir: str, processed_count: int, rgb_not_found_count: int, errors_count: int, total_count: int, has_rgb: bool):
        """生成汇总报告"""
        summary_path = os.path.join(output_dir, 'summary', 'summary_report.json')
        report = {
            '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
            '总图像数': total_count,
            '成功处理图像数': processed_count,
            '处理错误图像数': errors_count,
            '模型信息': {
                '设备': str(self.device),
                '输入尺寸': self.img_size
            }
        }
        if has_rgb:
            report['未找到RGB图像数'] = rgb_not_found_count
            report['输出目录结构'] = {
                '复原图像': 'restored_images/',
                '二值化图像': 'binary_images/',
                'RGB融合图': 'rgb_fusion/',
                '轮廓对比图': 'contour_comparison/',
                '汇总报告': 'summary/'
            }
        else:
            report['输出目录结构'] = {
                '复原图像': 'restored_images/',
                '二值化图像': 'binary_images/',
                '汇总报告': 'summary/'
            }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        self.logger.info("\n" + "=" * 60)
        self.logger.info("批量预测完成统计:")
        self.logger.info(f"  总图像数: {total_count}")
        self.logger.info(f"  成功处理: {processed_count}")
        self.logger.info(f"  处理错误: {errors_count}")
        if has_rgb:
            self.logger.info(f"  未找到RGB: {rgb_not_found_count}")
        self.logger.info(f"  输出目录: {output_dir}")
        self.logger.info(f"  汇总报告: {summary_path}")
def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Restore a directory of incomplete ear masks.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rgb-dir")
    args = parser.parse_args()
    predict_in_notebook(args.weights, args.input, args.rgb_dir, args.output)

def predict_in_notebook(model_path: str, incomplete_dir: str, rgb_dir: str = None, output_dir: str = "predictions"):
    """在Jupyter Notebook中使用的预测函数"""
    predictor = ImageRestorationPredictor(model_path=model_path)
    predictor.predict_batch(
        incomplete_dir=incomplete_dir,
        rgb_dir=rgb_dir,
        output_dir=output_dir,
        threshold=0.5
    )
if __name__ == "__main__":
    main()