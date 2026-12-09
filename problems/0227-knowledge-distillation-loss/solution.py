import numpy as np

def distillation_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 1.0
) -> float:
    """
    Compute knowledge distillation loss.
    
    L = T^2 * KL(softmax(teacher/T) || softmax(student/T))
    
    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature
        
    Returns:
        Distillation loss value
    """
    # Your code here
    student_logits = np.asarray(student_logits, dtype=np.float64)
    teacher_logits = np.asarray(teacher_logits, dtype=np.float64)

    scaled_teacher = teacher_logits / temperature
    scaled_student = student_logits / temperature

    def softmax(z):
        shifted = z - np.max(z, axis=-1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    p_teacher = softmax(scaled_teacher)
    q_student = softmax(scaled_student)

    eps = 1e-12
    p_safe = np.clip(p_teacher, eps, 1.0)
    q_safe = np.clip(q_student, eps, 1.0)

    kl_per_sample = np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)
    mean_kl = np.mean(kl_per_sample)

    return float((temperature**2) * mean_kl)