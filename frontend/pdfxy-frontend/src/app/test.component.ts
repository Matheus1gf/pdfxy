import { Component } from '@angular/core';
import { HttpClient } from '@angular/common/http';

@Component({
  selector: 'app-test',
  template: `
    <div style="padding: 20px; text-align: center; font-family: Arial, sans-serif;">
      <h1 style="color: #2c3e50;">🎉 PDFXY Frontend Funcionando!</h1>
      <p style="font-size: 18px; color: #34495e;">Sistema de Mapeamento Automático de PDFs com IA</p>
      <p style="font-size: 16px; color: #27ae60;">✅ Backend conectado com sucesso!</p>
      
      <div style="margin-top: 30px; padding: 20px; border: 2px solid #3498db; border-radius: 10px; max-width: 500px; margin-left: auto; margin-right: auto;">
        <h3>🧪 Teste de Upload</h3>
        <input type="file" #fileInput (change)="onFileSelected($event)" accept=".pdf" style="margin: 10px;">
        <br>
        <button (click)="testUpload()" [disabled]="!selectedFile || isUploading" 
                style="padding: 10px 20px; background: #3498db; color: white; border: none; border-radius: 5px; cursor: pointer;">
          {{ isUploading ? 'Processando...' : 'Testar Upload' }}
        </button>
        
        <div *ngIf="result" style="margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px; text-align: left;">
          <h4>✅ Resultado:</h4>
          <p><strong>Status:</strong> {{ result.success ? 'Sucesso' : 'Erro' }}</p>
          <p><strong>Mensagem:</strong> {{ result.message }}</p>
          <p *ngIf="result.data"><strong>Páginas:</strong> {{ result.data.numpages }}</p>
          <p *ngIf="result.data"><strong>Campos:</strong> {{ getTotalFields() }}</p>
        </div>
        
        <div *ngIf="error" style="margin-top: 20px; padding: 15px; background: #f8d7da; border-radius: 5px; color: #721c24;">
          <h4>❌ Erro:</h4>
          <p>{{ error }}</p>
        </div>
      </div>
      
      <div style="margin-top: 30px;">
        <a href="/upload" style="display: inline-block; padding: 10px 20px; background: #3498db; color: white; text-decoration: none; border-radius: 5px; margin: 0 10px;">📤 Upload Completo</a>
        <a href="/dashboard" style="display: inline-block; padding: 10px 20px; background: #e74c3c; color: white; text-decoration: none; border-radius: 5px; margin: 0 10px;">📊 Dashboard</a>
      </div>
    </div>
  `
})
export class TestComponent {
  selectedFile: File | null = null;
  isUploading = false;
  result: any = null;
  error: string = '';

  constructor(private http: HttpClient) {}

  onFileSelected(event: any): void {
    this.selectedFile = event.target.files[0];
    this.result = null;
    this.error = '';
  }

  testUpload(): void {
    if (!this.selectedFile) return;

    this.isUploading = true;
    this.result = null;
    this.error = '';

    const formData = new FormData();
    formData.append('file', this.selectedFile);

    this.http.post('http://localhost:8000/api/upload', formData)
      .subscribe({
        next: (response: any) => {
          this.result = response;
          this.isUploading = false;
          console.log('Upload teste bem-sucedido:', response);
        },
        error: (error) => {
          this.error = 'Erro: ' + (error.message || 'Erro desconhecido');
          this.isUploading = false;
          console.error('Erro no upload teste:', error);
        }
      });
  }

  getTotalFields(): number {
    if (!this.result?.data?.pages) return 0;
    return this.result.data.pages.reduce((total: number, page: any) => 
      total + (page.elements?.length || 0), 0);
  }
}
