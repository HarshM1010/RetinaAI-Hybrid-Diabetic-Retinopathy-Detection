from torchvision.models import resnet50, resnet18, ResNet50_Weights, ResNet18_Weights

def build(name='resnet50'):
    if name == 'resnet50': model = resnet50(weights=ResNet50_Weights.DEFAULT)
    elif name == 'resnet18': model = resnet18(weights=ResNet18_Weights.DEFAULT)
    else: raise ValueError(name)
    model.requires_grad_(False)
    return model.eval()
