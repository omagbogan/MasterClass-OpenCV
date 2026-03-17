import cv2
import sys

def main():
    # Charger le classificateur
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if face_cascade.empty():
        print("Erreur: Impossible de charger le classificateur")
        return
    
    # Ouvrir la caméra
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Erreur: Impossible d'ouvrir la caméra")
        return
    
    print("Application de détection de visages démarrée!")
    print("Appuyez sur 'q' pour quitter")
    
    while True:
        ret, frame = video_capture.read()
        
        if not ret:
            print("Erreur de lecture de la caméra")
            break
        
        # Traitement de l'image
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Dessiner les rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, 'Visage', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Afficher le compteur
        cv2.putText(frame, f'Visages: {len(faces)}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Detection de visages', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video_capture.release()
    cv2.destroyAllWindows()
    print("Application fermée")

if __name__ == "__main__":
    main()