"""
Model training module for parking space classification
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


class ParkingModelTrainer:
    """Train a CNN model for parking space classification"""
    
    def __init__(self, img_size=(48, 48)):
        """
        Initialize trainer
        
        Args:
            img_size: Input image size (height, width)
        """
        self.img_size = img_size
        self.model = None
        self.history = None
    
    def build_model(self):
        """Build CNN architecture"""
        model = keras.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 
                    tf.keras.metrics.Precision(),
                    tf.keras.metrics.Recall()]
        )
        
        self.model = model
        return model
    
    def load_data(self, data_dir, validation_split=0.2):
        """
        Load and prepare training data
        
        Args:
            data_dir: Directory containing 'empty' and 'occupied' subdirectories
            validation_split: Fraction of data to use for validation
            
        Returns:
            (X_train, y_train), (X_val, y_val)
        """
        data_path = Path(data_dir)
        
        images = []
        labels = []
        
        # Load empty parking spaces (label = 1)
        empty_dir = data_path / 'empty'
        if empty_dir.exists():
            for img_path in empty_dir.glob('*.jpg'):
                img = cv2.imread(str(img_path))
                img = cv2.resize(img, self.img_size)
                images.append(img)
                labels.append(1)
        
        # Load occupied parking spaces (label = 0)
        occupied_dir = data_path / 'occupied'
        if occupied_dir.exists():
            for img_path in occupied_dir.glob('*.jpg'):
                img = cv2.imread(str(img_path))
                img = cv2.resize(img, self.img_size)
                images.append(img)
                labels.append(0)
        
        # Convert to numpy arrays
        X = np.array(images, dtype=np.float32) / 255.0
        y = np.array(labels, dtype=np.float32)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        return (X_train, y_train), (X_val, y_val)
    
    def train(self, train_data, val_data, epochs=50, batch_size=32):
        """
        Train the model
        
        Args:
            train_data: (X_train, y_train)
            val_data: (X_val, y_val)
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            Training history
        """
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, test_data):
        """
        Evaluate model on test data
        
        Args:
            test_data: (X_test, y_test)
            
        Returns:
            Evaluation metrics
        """
        X_test, y_test = test_data
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {
            'loss': results[0],
            'accuracy': results[1],
            'precision': results[2],
            'recall': results[3]
        }
        
        return metrics
    
    def plot_history(self, save_path='results/training_history.png'):
        """
        Plot training history
        
        Args:
            save_path: Path to save plot
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
        
        plt.show()
    
    def save_model(self, filepath='models/parking_model.h5'):
        """
        Save trained model
        
        Args:
            filepath: Path to save model
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to: {filepath}")


def main():
    """Main training function"""
    print("Parking Space Classification Model Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = ParkingModelTrainer(img_size=(48, 48))
    
    # Build model
    print("\nBuilding model...")
    model = trainer.build_model()
    model.summary()
    
    # For demonstration, create synthetic data
    print("\nGenerating synthetic training data...")
    X_train = np.random.rand(1000, 48, 48, 3)
    y_train = np.random.randint(0, 2, 1000)
    X_val = np.random.rand(200, 48, 48, 3)
    y_val = np.random.randint(0, 2, 200)
    
    # Train model
    print("\nTraining model...")
    trainer.train(
        (X_train, y_train),
        (X_val, y_val),
        epochs=10,
        batch_size=32
    )
    
    # Plot history
    trainer.plot_history()
    
    # Save model
    trainer.save_model()
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
