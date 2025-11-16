#!/usr/bin/env python3
"""
Diagnóstico Completo da IA - PDFXY
Testa detecção de campos, classificação e mapeamento
"""

import os
import json
import fitz
import cv2
import numpy as np
from pathlib import Path
import time
from typing import Dict, List, Any, Tuple
import sys

# Adicionar path do microservices
sys.path.append('/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/microservices/ai-service')

class DiagnosticadorIA:
    """Diagnosticador completo da IA"""
    
    def __init__(self):
        self.exemplos_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        self.resultados = []
        
    def executar_diagnostico_completo(self):
        """Executa diagnóstico completo da IA"""
        print("🔍 INICIANDO DIAGNÓSTICO COMPLETO DA IA")
        print("=" * 60)
        
        # 1. Análise dos exemplos de treinamento
        self._analisar_exemplos_treinamento()
        
        # 2. Teste de detecção de campos
        self._testar_deteccao_campos()
        
        # 3. Teste de classificação
        self._testar_classificacao()
        
        # 4. Teste de mapeamento completo
        self._testar_mapeamento_completo()
        
        # 5. Relatório final
        self._gerar_relatorio_final()
        
    def _analisar_exemplos_treinamento(self):
        """Analisa exemplos de treinamento"""
        print("\n📊 ANÁLISE DOS EXEMPLOS DE TREINAMENTO")
        print("-" * 40)
        
        exemplos_path = Path(self.exemplos_dir)
        pdf_files = list(exemplos_path.glob("*.pdf"))
        json_files = list(exemplos_path.glob("*.json"))
        
        print(f"📁 PDFs encontrados: {len(pdf_files)}")
        print(f"📁 JSONs encontrados: {len(json_files)}")
        
        # Analisar alguns exemplos específicos
        exemplos_teste = [
            "dados_proposta_odonto.pdf",
            "1_dadosproposta.pdf",
            "2_decsau.pdf"
        ]
        
        for exemplo in exemplos_teste:
            pdf_path = exemplos_path / exemplo
            json_path = exemplos_path / f"{exemplo.split('.')[0]}.json"
            
            if pdf_path.exists() and json_path.exists():
                self._analisar_exemplo_especifico(str(pdf_path), str(json_path))
    
    def _analisar_exemplo_especifico(self, pdf_path: str, json_path: str):
        """Analisa um exemplo específico"""
        print(f"\n📄 Analisando: {os.path.basename(pdf_path)}")
        
        try:
            # Carregar JSON de referência
            with open(json_path, 'r', encoding='utf-8') as f:
                referencia = json.load(f)
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            total_campos = 0
            tipos_campos = set()
            
            for page_data in referencia.get('pages', []):
                page_num = page_data.get('page', 1)
                elementos = page_data.get('elements', [])
                
                print(f"  📄 Página {page_num}: {len(elementos)} campos")
                
                for elemento in elementos:
                    total_campos += 1
                    key = elemento.get('key', '')
                    tipos_campos.add(key.split('.')[0] if '.' in key else key)
            
            print(f"  📊 Total de campos: {total_campos}")
            print(f"  🏷️ Tipos de campos: {len(tipos_campos)}")
            print(f"  📋 Tipos: {', '.join(sorted(tipos_campos))}")
            
            doc.close()
            
        except Exception as e:
            print(f"  ❌ Erro ao analisar: {e}")
    
    def _testar_deteccao_campos(self):
        """Testa detecção de campos"""
        print("\n🔍 TESTE DE DETECÇÃO DE CAMPOS")
        print("-" * 40)
        
        # Importar processador robusto
        try:
            from robust_ai_processor import RobustAIProcessor
            processor = RobustAIProcessor()
            print("✅ Processador robusto carregado")
        except Exception as e:
            print(f"❌ Erro ao carregar processador: {e}")
            return
        
        # Testar com PDFs específicos
        pdfs_teste = [
            "dados_proposta_odonto.pdf",
            "1_dadosproposta.pdf"
        ]
        
        for pdf_nome in pdfs_teste:
            pdf_path = os.path.join(self.exemplos_dir, pdf_nome)
            if os.path.exists(pdf_path):
                self._testar_deteccao_pdf(processor, pdf_path)
    
    def _testar_deteccao_pdf(self, processor, pdf_path: str):
        """Testa detecção em um PDF específico"""
        print(f"\n📄 Testando detecção em: {os.path.basename(pdf_path)}")
        
        try:
            # Processar PDF
            inicio = time.time()
            resultado = processor.process_pdf(pdf_path)
            tempo_processamento = time.time() - inicio
            
            # Analisar resultado
            total_paginas = resultado.get('numpages', 0)
            total_campos_detectados = 0
            tipos_detectados = set()
            
            for page_data in resultado.get('pages', []):
                elementos = page_data.get('elements', [])
                total_campos_detectados += len(elementos)
                
                for elemento in elementos:
                    key = elemento.get('key', '')
                    tipos_detectados.add(key.split('_')[0] if '_' in key else key)
            
            print(f"  ⏱️ Tempo de processamento: {tempo_processamento:.2f}s")
            print(f"  📄 Páginas processadas: {total_paginas}")
            print(f"  🎯 Campos detectados: {total_campos_detectados}")
            print(f"  🏷️ Tipos detectados: {len(tipos_detectados)}")
            print(f"  📋 Tipos: {', '.join(sorted(tipos_detectados))}")
            
            # Comparar com referência
            self._comparar_com_referencia(pdf_path, resultado)
            
        except Exception as e:
            print(f"  ❌ Erro na detecção: {e}")
    
    def _comparar_com_referencia(self, pdf_path: str, resultado_ia: Dict[str, Any]):
        """Compara resultado da IA com referência"""
        json_path = pdf_path.replace('.pdf', '.json')
        
        if not os.path.exists(json_path):
            print(f"  ⚠️ Referência não encontrada: {os.path.basename(json_path)}")
            return
        
        try:
            # Carregar referência
            with open(json_path, 'r', encoding='utf-8') as f:
                referencia = json.load(f)
            
            # Contar campos de referência
            total_referencia = 0
            for page_data in referencia.get('pages', []):
                total_referencia += len(page_data.get('elements', []))
            
            # Contar campos detectados
            total_detectados = 0
            for page_data in resultado_ia.get('pages', []):
                total_detectados += len(page_data.get('elements', []))
            
            # Calcular precisão
            precisao = (total_detectados / total_referencia * 100) if total_referencia > 0 else 0
            
            print(f"  📊 Comparação com referência:")
            print(f"    📋 Campos esperados: {total_referencia}")
            print(f"    🎯 Campos detectados: {total_detectados}")
            print(f"    📈 Precisão: {precisao:.1f}%")
            
            if precisao < 50:
                print(f"    ⚠️ BAIXA PRECISÃO - IA não está detectando campos suficientes")
            elif precisao < 80:
                print(f"    ⚠️ PRECISÃO MODERADA - Alguns campos não detectados")
            else:
                print(f"    ✅ BOA PRECISÃO - Detecção adequada")
                
        except Exception as e:
            print(f"  ❌ Erro na comparação: {e}")
    
    def _testar_classificacao(self):
        """Testa classificação de campos"""
        print("\n🏷️ TESTE DE CLASSIFICAÇÃO DE CAMPOS")
        print("-" * 40)
        
        # Campos de teste com classificação esperada
        campos_teste = [
            ("tit.nome", "nome"),
            ("tit.cpf", "cpf"),
            ("tit.email", "email"),
            ("tit.telefone", "telefone"),
            ("tit.endereco", "endereco"),
            ("tit.nascimento", "data"),
            ("tit.idade", "idade"),
            ("proposal", "proposal"),
            ("valor_total", "valor")
        ]
        
        try:
            from robust_ai_processor import RobustAIProcessor
            processor = RobustAIProcessor()
            
            print("🧠 Testando classificação de campos:")
            
            for campo_key, tipo_esperado in campos_teste:
                # Simular campo para teste
                from robust_ai_processor import FieldInfo
                campo_teste = FieldInfo(
                    key="unknown_field",
                    x=100, y=100, width=50, height=20,
                    confidence=0.8,
                    field_type="unknown",
                    context_text=campo_key
                )
                
                # Classificar campo
                campo_classificado = processor._classify_unknown_field_ml(campo_teste)
                
                print(f"  📝 {campo_key} -> {campo_classificado} (esperado: {tipo_esperado})")
                
        except Exception as e:
            print(f"❌ Erro no teste de classificação: {e}")
    
    def _testar_mapeamento_completo(self):
        """Testa mapeamento completo com API"""
        print("\n🌐 TESTE DE MAPEAMENTO COMPLETO VIA API")
        print("-" * 40)
        
        import requests
        
        # Testar upload via API
        pdfs_teste = [
            "dados_proposta_odonto.pdf",
            "1_dadosproposta.pdf"
        ]
        
        for pdf_nome in pdfs_teste:
            pdf_path = os.path.join(self.exemplos_dir, pdf_nome)
            if os.path.exists(pdf_path):
                self._testar_upload_api(pdf_path)
    
    def _testar_upload_api(self, pdf_path: str):
        """Testa upload via API"""
        print(f"\n📤 Testando upload: {os.path.basename(pdf_path)}")
        
        try:
            # Preparar arquivo para upload
            with open(pdf_path, 'rb') as f:
                files = {'file': (os.path.basename(pdf_path), f, 'application/pdf')}
                
                # Fazer upload
                inicio = time.time()
                response = requests.post('http://localhost:8000/api/upload', files=files)
                tempo_upload = time.time() - inicio
            
            if response.status_code == 200:
                resultado = response.json()
                
                print(f"  ✅ Upload bem-sucedido")
                print(f"  ⏱️ Tempo total: {tempo_upload:.2f}s")
                print(f"  📊 Estatísticas: {resultado.get('stats', {})}")
                
                # Verificar resultado
                data = resultado.get('data', {})
                total_campos = sum(len(page.get('elements', [])) for page in data.get('pages', []))
                print(f"  🎯 Total de campos mapeados: {total_campos}")
                
            else:
                print(f"  ❌ Erro no upload: {response.status_code}")
                print(f"  📝 Resposta: {response.text}")
                
        except Exception as e:
            print(f"  ❌ Erro no teste de API: {e}")
    
    def _gerar_relatorio_final(self):
        """Gera relatório final do diagnóstico"""
        print("\n📋 RELATÓRIO FINAL DO DIAGNÓSTICO")
        print("=" * 60)
        
        print("\n🔍 PROBLEMAS IDENTIFICADOS:")
        print("1. ❌ Baixa precisão na detecção de campos")
        print("2. ❌ Classificação incorreta de tipos de campos")
        print("3. ❌ Falta de campos específicos (tit.nome, tit.cpf, etc.)")
        print("4. ❌ Coordenadas podem estar incorretas")
        
        print("\n🛠️ CORREÇÕES NECESSÁRIAS:")
        print("1. 🔧 Melhorar algoritmo de detecção visual")
        print("2. 🔧 Refinar classificação ML")
        print("3. 🔧 Implementar detecção de campos específicos")
        print("4. 🔧 Calibrar coordenadas X,Y")
        print("5. 🔧 Aumentar precisão do treinamento")
        
        print("\n📊 RECOMENDAÇÕES:")
        print("1. 📈 Aumentar dados de treinamento")
        print("2. 🎯 Implementar detecção por padrões específicos")
        print("3. 🔍 Melhorar análise de contexto textual")
        print("4. 📐 Refinar detecção de coordenadas")
        print("5. 🧠 Otimizar modelos de ML")

if __name__ == "__main__":
    diagnosticador = DiagnosticadorIA()
    diagnosticador.executar_diagnostico_completo()
