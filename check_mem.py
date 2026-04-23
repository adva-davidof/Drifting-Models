
import torch
from model import DriftDiT_Small
from train import CIFAR10_CONFIG
import os

def estimate_memory():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("No GPU found. Testing on CPU...")

    config = CIFAR10_CONFIG.copy()
    
    # Model config
    img_size = config["img_size"]
    in_channels = config["in_channels"]
    num_classes = config["num_classes"]
    
    # Batch config (Algorithm 1 uses batch_nc * batch_n_neg)
    batch_size = config["batch_nc"] * config["batch_n_neg"]
    
    print(f"Testing model: DriftDiT-Small")
    print(f"Batch size: {batch_size}")
    
    try:
        # 1. Parameter Memory
        model = DriftDiT_Small(
            img_size=img_size,
            in_channels=in_channels,
            num_classes=num_classes
        ).to(device)
        
        param_count = sum(p.numel() for p in model.parameters())
        param_mem = param_count * 4 / (1024**2) # Float32
        
        # 2. Gradient Memory
        grad_mem = param_mem
        
        # 3. Optimizer Memory (AdamW: 2 states per param)
        opt_mem = param_count * 8 / (1024**2)
        
        print(f"Static Memory (Params + Grads + Optimizer): {param_mem + grad_mem + opt_mem:.2f} MB")

        # 4. Activation Memory (Dry run)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            
        noise = torch.randn(batch_size, in_channels, img_size, img_size, device=device)
        labels = torch.randint(0, num_classes, (batch_size,), device=device)
        alpha = torch.rand(batch_size, device=device)
        
        # Forward pass
        output = model(noise, labels, alpha)
        
        # Simulated Loss + Backward
        loss = output.sum()
        loss.backward()
        
        if device.type == "cuda":
            peak_mem = torch.cuda.max_memory_allocated() / (1024**2)
            total_free, total_gpu = torch.cuda.mem_get_info()
            print(f"Peak Memory during training step: {peak_mem:.2f} MB")
            print(f"Total GPU Memory: {total_gpu / (1024**2):.2f} MB")
            print(f"Available GPU Memory: {total_free / (1024**2):.2f} MB")
            
            if peak_mem < (total_free / (1024**2)) * 0.9:
                print("SUCCESS: Model should fit comfortably.")
            else:
                print("WARNING: Memory is tight. Consider reducing batch size.")
        else:
            print("Completed dry run on CPU.")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("FAILURE: Out of Memory (OOM) detected.")
        else:
            raise e

if __name__ == "__main__":
    estimate_memory()
