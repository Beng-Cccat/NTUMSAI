
# hf auth login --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
import json
import requests
import os
from PIL import Image
import torch
import numpy as np
import json
from tqdm import tqdm
from diffusers import DiffusionPipeline
from huggingface_hub import whoami
from diffusers import AutoPipelineForText2Image



# 检查环境
print("🔍 检查环境...")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"GPU 设备: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'None'}")
try:
    whoami()
    print(True)
except:
    print("❌ 未认证，需要登录")





def generate_single_image(pipe, prompt, output_path, steps=1, guidance_scale=0.0):
  
    try:
        print(f"🎨 生成: {prompt}")
        
        # 生成图像
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                # negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                width=512,
                height=512
                # generator=torch.Generator("cuda").manual_seed(torch.seed())  
            )
       
   
        image = result.images[0]
        image.save(output_path)
        print(f"✅ 保存到: {output_path}")
        
        return {
            'success': True,
            'image_path': output_path,
            'prompt': prompt,
            'image': image
        }
        
    except Exception as e:
        print(f"❌ 生成失败: {e}")
        return {
            'success': False,
            'error': str(e),
            'prompt': prompt
        }

def batch_generate_from_json(pipe, json_file, output_dir="generated_images", max_items=50):
    """从 JSON 文件批量生成图像"""
    

    os.makedirs(output_dir, exist_ok=True)
    

    with open(json_file, 'r') as f:
        coco_data = json.load(f)
    
    results = []
    
    print(f"🚀 开始批量生成 {len(coco_data)} 张图像...")
    
    for i, item in enumerate(tqdm(coco_data)):
        prompt = item['caption']
        output_filename = f"coco_{i:04d}.png"
        output_path = os.path.join(output_dir, output_filename)
        
     
        result = generate_single_image(
            pipe=pipe,
            prompt=prompt,
            output_path=output_path,
            steps=1,  
            guidance_scale=0.0
        )
        
        result['item_id'] = i
        result['original_caption'] = prompt
        results.append(result)
        
   
        if (i + 1) % 10 == 0:
            success_count = sum(1 for r in results if r['success'])
            print(f"📊 进度: {i+1}/{min(len(coco_data), max_items)} | 成功: {success_count}")
    

    with open('generation_results.json', 'w') as f:
        json.dump([r for r in results if 'image' not in r], f, indent=2)  # 不保存图像对象
    
    success_count = sum(1 for r in results if r['success'])
    print(f"\n🎉 批量生成完成! 成功: {success_count}/{len(results)}")
    
    return results

def main():
    
   
    # pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-3.5-large", dtype=torch.bfloat16, device_map="cuda")
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16")  
    pipe = pipe.to("cuda")
    print("\n🧪 测试单张生成...")
    test_result = generate_single_image(
        pipe=pipe,
        prompt="A capybara made of voxels sitting in a field",
        output_path="test_image.png"
    )
    
    if not test_result['success']:
        print("❌ 单张测试失败，停止执行")
        return

    print("\n" + "="*50)
    print("🎉 任务完成总结")
    print("="*50)
    print(f"总生成数量: {len(generation_results)}")
    print(f"成功数量: {sum(1 for r in generation_results if r['success'])}")

if __name__ == "__main__":
    main()