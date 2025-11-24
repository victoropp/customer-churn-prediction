"""
Generate professional cover images for Customer Churn Prediction project.
Creates clean, illustrative images without metrics - focusing on the concept.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np
from pathlib import Path

# Create output directory
output_dir = Path(__file__).parent.parent / "social_media"
output_dir.mkdir(exist_ok=True)

def create_linkedin_cover():
    """Create LinkedIn cover image - customer journey visualization."""
    fig, ax = plt.subplots(figsize=(16, 9), facecolor='#1a1a2e')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    
    # Gradient background
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    gradient = np.hstack([gradient] * 256)
    
    # Create blue-purple gradient
    extent = [0, 16, 0, 9]
    ax.imshow(gradient, aspect='auto', cmap='twilight_shifted', 
              extent=extent, alpha=0.6)
    
    # Draw customer journey paths
    # Staying customers (glowing paths)
    for i in range(5):
        y_start = 2 + i * 1.2
        x_points = np.linspace(2, 14, 50)
        y_points = y_start + 0.3 * np.sin(x_points * 0.5) * np.random.rand()
        
        # Glowing effect
        ax.plot(x_points, y_points, color='#4CAF50', linewidth=3, 
                alpha=0.7, zorder=1)
        ax.plot(x_points, y_points, color='#81C784', linewidth=6, 
                alpha=0.3, zorder=0)
        
        # End point (engaged customer)
        ax.scatter(14, y_points[-1], s=200, color='#4CAF50', 
                  alpha=0.8, zorder=2, edgecolors='white', linewidths=2)
    
    # Churning customers (fading paths)
    for i in range(3):
        y_start = 2.5 + i * 1.5
        x_points = np.linspace(2, 10, 50)
        y_points = y_start - 0.2 * (x_points - 2) + 0.2 * np.sin(x_points)
        
        # Fading effect
        alphas = np.linspace(0.7, 0.1, len(x_points))
        for j in range(len(x_points) - 1):
            ax.plot(x_points[j:j+2], y_points[j:j+2], 
                   color='#FF5252', linewidth=2, alpha=alphas[j])
        
        # Fading end point
        ax.scatter(x_points[-1], y_points[-1], s=150, 
                  color='#FF5252', alpha=0.3, zorder=2)
    
    # Add neural network nodes in background
    for _ in range(20):
        x = np.random.uniform(1, 15)
        y = np.random.uniform(1, 8)
        size = np.random.uniform(30, 100)
        ax.scatter(x, y, s=size, color='white', alpha=0.05, zorder=-1)
    
    # Add subtle data flow lines
    for _ in range(10):
        x_start = np.random.uniform(0, 8)
        y_start = np.random.uniform(0, 9)
        x_end = x_start + np.random.uniform(2, 6)
        y_end = y_start + np.random.uniform(-2, 2)
        
        ax.plot([x_start, x_end], [y_start, y_end], 
               color='white', linewidth=0.5, alpha=0.1, 
               linestyle='--', zorder=-2)
    
    # Title area (subtle)
    title_box = FancyBboxPatch((0.5, 7.5), 15, 1.2, 
                               boxstyle="round,pad=0.1",
                               facecolor='#1a1a2e', 
                               edgecolor='none',
                               alpha=0.7, zorder=3)
    ax.add_patch(title_box)
    
    ax.text(8, 8.1, 'Customer Churn Prediction', 
           fontsize=42, fontweight='bold', color='white',
           ha='center', va='center', zorder=4,
           family='sans-serif')
    
    # Subtitle
    ax.text(8, 7.7, 'AI-Powered Customer Retention', 
           fontsize=20, color='white', alpha=0.7,
           ha='center', va='center', zorder=4,
           family='sans-serif', style='italic')
    
    plt.tight_layout(pad=0)
    output_path = output_dir / "linkedin_cover.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='#1a1a2e', edgecolor='none')
    print(f"✅ LinkedIn cover saved to: {output_path}")
    plt.close()


def create_kaggle_cover():
    """Create Kaggle cover image - predictive analytics visualization."""
    fig, ax = plt.subplots(figsize=(12, 12), facecolor='#0f0f23')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Purple-blue gradient background
    gradient_x = np.linspace(0, 1, 256)
    gradient_y = np.linspace(0, 1, 256)
    X, Y = np.meshgrid(gradient_x, gradient_y)
    
    # Create radial gradient
    R = np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)
    gradient = 1 - R / R.max()
    
    extent = [0, 10, 0, 10]
    ax.imshow(gradient, aspect='auto', cmap='twilight', 
              extent=extent, alpha=0.8)
    
    # Central hub (AI/ML core)
    center_x, center_y = 5, 5
    
    # Draw central node
    central_circle = Circle((center_x, center_y), 0.8, 
                           facecolor='#667eea', edgecolor='white',
                           linewidth=3, alpha=0.9, zorder=5)
    ax.add_patch(central_circle)
    
    # Add ML icon representation (brain-like pattern)
    for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
        x = center_x + 0.4 * np.cos(angle)
        y = center_y + 0.4 * np.sin(angle)
        small_circle = Circle((x, y), 0.1, facecolor='white', 
                             alpha=0.6, zorder=6)
        ax.add_patch(small_circle)
    
    # Customer nodes around the center
    num_customers = 12
    angles = np.linspace(0, 2*np.pi, num_customers, endpoint=False)
    
    for i, angle in enumerate(angles):
        # Position
        radius = 3.5
        x = center_x + radius * np.cos(angle)
        y = center_y + radius * np.sin(angle)
        
        # Determine if churned or retained
        is_churned = i % 3 == 0  # 1/3 churn
        
        if is_churned:
            # Churned customer (red, fading)
            color = '#FF5252'
            alpha = 0.4
            size = 0.3
        else:
            # Retained customer (green, bright)
            color = '#4CAF50'
            alpha = 0.8
            size = 0.35
        
        # Draw customer node
        customer_circle = Circle((x, y), size, facecolor=color,
                                edgecolor='white', linewidth=2,
                                alpha=alpha, zorder=3)
        ax.add_patch(customer_circle)
        
        # Connection to center (data flow)
        if is_churned:
            line_color = '#FF5252'
            line_alpha = 0.2
            linestyle = '--'
        else:
            line_color = '#4CAF50'
            line_alpha = 0.4
            linestyle = '-'
        
        # Draw connection
        ax.plot([center_x, x], [center_y, y], 
               color=line_color, linewidth=2, 
               alpha=line_alpha, linestyle=linestyle, zorder=1)
        
        # Add data points along the line
        for t in np.linspace(0.2, 0.8, 3):
            px = center_x + t * (x - center_x)
            py = center_y + t * (y - center_y)
            ax.scatter(px, py, s=20, color='white', 
                      alpha=0.3, zorder=2)
    
    # Add floating data particles
    for _ in range(30):
        px = np.random.uniform(1, 9)
        py = np.random.uniform(1, 9)
        size = np.random.uniform(10, 40)
        ax.scatter(px, py, s=size, color='white', 
                  alpha=np.random.uniform(0.05, 0.15), zorder=0)
    
    # Title
    title_box = FancyBboxPatch((1, 8.5), 8, 1, 
                               boxstyle="round,pad=0.15",
                               facecolor='#0f0f23', 
                               edgecolor='white',
                               linewidth=2,
                               alpha=0.8, zorder=7)
    ax.add_patch(title_box)
    
    ax.text(5, 9, 'Customer Churn', 
           fontsize=38, fontweight='bold', color='white',
           ha='center', va='center', zorder=8,
           family='sans-serif')
    ax.text(5, 8.7, 'Prediction', 
           fontsize=38, fontweight='bold', color='#667eea',
           ha='center', va='center', zorder=8,
           family='sans-serif')
    
    # Subtitle
    subtitle_box = FancyBboxPatch((2, 0.8), 6, 0.6, 
                                 boxstyle="round,pad=0.1",
                                 facecolor='#0f0f23', 
                                 edgecolor='none',
                                 alpha=0.7, zorder=7)
    ax.add_patch(subtitle_box)
    
    ax.text(5, 1.1, 'Machine Learning for Customer Retention', 
           fontsize=18, color='white', alpha=0.8,
           ha='center', va='center', zorder=8,
           family='sans-serif', style='italic')
    
    plt.tight_layout(pad=0)
    output_path = output_dir / "kaggle_cover.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='#0f0f23', edgecolor='none')
    print(f"✅ Kaggle cover saved to: {output_path}")
    plt.close()


def create_github_social_preview():
    """Create GitHub social preview image."""
    fig, ax = plt.subplots(figsize=(12, 6.3), facecolor='#0d1117')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.3)
    ax.axis('off')
    
    # Dark gradient background
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    gradient = np.hstack([gradient] * 256)
    
    extent = [0, 12, 0, 6.3]
    ax.imshow(gradient, aspect='auto', cmap='twilight_shifted', 
              extent=extent, alpha=0.4)
    
    # Simple visualization: retention funnel
    funnel_x = [3, 9, 9, 3, 3]
    funnel_y = [5, 5, 1.5, 2.5, 5]
    
    # Retained customers (green section)
    ax.fill([3, 7, 7, 3], [5, 5, 2.5, 3.5], 
           color='#4CAF50', alpha=0.3, zorder=1)
    
    # Churned customers (red section)
    ax.fill([7, 9, 9, 7], [5, 5, 1.5, 2.5], 
           color='#FF5252', alpha=0.3, zorder=1)
    
    # Outline
    ax.plot(funnel_x, funnel_y, color='white', 
           linewidth=3, alpha=0.6, zorder=2)
    
    # Labels
    ax.text(5, 4, 'Retained', fontsize=24, color='#4CAF50',
           ha='center', va='center', fontweight='bold', zorder=3)
    ax.text(8, 3.5, 'Churn', fontsize=20, color='#FF5252',
           ha='center', va='center', fontweight='bold', zorder=3)
    
    # Title
    ax.text(6, 5.8, 'Customer Churn Prediction', 
           fontsize=36, fontweight='bold', color='white',
           ha='center', va='top', zorder=4,
           family='sans-serif')
    
    # Subtitle
    ax.text(6, 0.8, 'AI-Powered Retention Analytics', 
           fontsize=18, color='white', alpha=0.7,
           ha='center', va='center', zorder=4,
           family='sans-serif', style='italic')
    
    plt.tight_layout(pad=0)
    output_path = output_dir / "github_social_preview.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='#0d1117', edgecolor='none')
    print(f"✅ GitHub social preview saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("GENERATING COVER IMAGES")
    print("="*60 + "\n")
    
    print("Creating LinkedIn cover image...")
    create_linkedin_cover()
    
    print("\nCreating Kaggle cover image...")
    create_kaggle_cover()
    
    print("\nCreating GitHub social preview...")
    create_github_social_preview()
    
    print("\n" + "="*60)
    print("✅ ALL COVER IMAGES GENERATED SUCCESSFULLY!")
    print("="*60)
    print(f"\nImages saved to: social_media/")
    print("  - linkedin_cover.png (16:9)")
    print("  - kaggle_cover.png (square)")
    print("  - github_social_preview.png (1200x630)")
    print("\n")
