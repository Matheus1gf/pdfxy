#!/usr/bin/env python3
"""
Teste rápido do sistema de aprendizado inteligente
"""

import sys
import os
sys.path.append('/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/microservices/ai-service')

from smart_learning_detector import SmartLearningDetector
import json

def test_smart_learning():
    print("🧪 Testando sistema de aprendizado inteligente...")
    
    try:
        # Inicializar detector
        detector = SmartLearningDetector()
        print("✅ Detector inicializado com sucesso")
        
        # Testar com PDF de exemplo
        pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
        
        if os.path.exists(pdf_path):
            print(f"📄 Processando: {pdf_path}")
            result = detector.process_pdf(pdf_path)
            
            print(f"📊 Resultado:")
            print(f"   - Páginas: {result['numpages']}")
            
            total_fields = 0
            for page in result['pages']:
                fields_count = len(page['elements'])
                total_fields += fields_count
                print(f"   - Página {page['page']}: {fields_count} campos")
            
            print(f"   - Total de campos detectados: {total_fields}")
            
            # Mostrar alguns campos como exemplo
            if result['pages'] and result['pages'][0]['elements']:
                print("\n🎯 Primeiros campos detectados:")
                for i, field in enumerate(result['pages'][0]['elements'][:5]):
                    print(f"   {i+1}. {field['key']} - ({field['point']['X']}, {field['point']['Y']})")
            
            return True
            
        else:
            print(f"❌ Arquivo não encontrado: {pdf_path}")
            return False
            
    except Exception as e:
        print(f"❌ Erro no teste: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_smart_learning()
    if success:
        print("\n🎉 Teste concluído com sucesso!")
    else:
        print("\n💥 Teste falhou!")
