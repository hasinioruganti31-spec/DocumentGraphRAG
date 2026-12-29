
import { useState, useEffect, useCallback } from 'react'
import axios from 'axios'
import {
  BookOpen,
  LayoutDashboard,
  MessageSquare,
  FolderOpen,
  Settings,
  UploadCloud,
  Search,
  Bell,
  Plus,
  FileText,
  Network,
  Sparkles,
  Send,
  ChevronRight,
  Database,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  Menu,
  X,
  Trash2,
  Paperclip,
  PanelLeftClose,
  RefreshCw,
  AlertCircle
} from 'lucide-react'

import './App.css'

const API = 'http://127.0.0.1:8000'

const api = axios.create({
  baseURL: API,
  timeout: 300000
})

function App() {
  const [activePage, setActivePage] = useState('Chatbot')
  const [documents, setDocuments] = useState([])
  const [selectedDocumentIds, setSelectedDocumentIds] = useState([])
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [searchTerm, setSearchTerm] = useState('')
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [loadingDocuments, setLoadingDocuments] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const navigation = [
    { name: 'Dashboard', icon: LayoutDashboard },
    { name: 'Chatbot', icon: MessageSquare },
    { name: 'Documents', icon: FolderOpen },
    { name: 'Knowledge Graph', icon: Network },
    { name: 'Settings', icon: Settings }
  ]

  const loadDocuments = useCallback(async () => {
    try {
      setLoadingDocuments(true)
      const response = await api.get('/api/documents/')
      const docs = response.data.documents || []

      setDocuments(docs)

      setSelectedDocumentIds(previous =>
        previous.filter(id =>
          docs.some(doc => doc.document_id === id && doc.status === 'ready')
        )
      )
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        'Could not connect to the backend. Check that FastAPI is running.'
      )
    } finally {
      setLoadingDocuments(false)
    }
  }, [])

  useEffect(() => {
    loadDocuments()
  }, [loadDocuments])

  useEffect(() => {
    const hasProcessingDocuments = documents.some(
      doc => doc.status === 'processing' || doc.status === 'uploaded'
    )

    if (!hasProcessingDocuments) return

    const timer = setInterval(() => {
      loadDocuments()
    }, 5000)

    return () => clearInterval(timer)
  }, [documents, loadDocuments])

  const handleUpload = async event => {
    const files = Array.from(event.target.files || [])
    event.target.value = ''

    if (!files.length) return

    const pdfFiles = files.filter(file =>
      file.type === 'application/pdf' ||
      file.name.toLowerCase().endsWith('.pdf')
    )

    if (!pdfFiles.length) {
      setError('Please select PDF files only.')
      return
    }

    setError('')
    setSuccess('')
    setUploading(true)

    let uploadedCount = 0

    try {
      for (const file of pdfFiles) {
        const formData = new FormData()
        formData.append('file', file)

        await api.post('/api/documents/upload', formData)
        uploadedCount++
      }

      setSuccess(
        `${uploadedCount} PDF file(s) uploaded. Processing has started.`
      )

      await loadDocuments()
      setActivePage('Documents')
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        `Upload failed. ${uploadedCount} file(s) uploaded successfully.`
      )
      await loadDocuments()
    } finally {
      setUploading(false)
    }
  }

  const toggleDocument = documentId => {
    setSelectedDocumentIds(previous =>
      previous.includes(documentId)
        ? previous.filter(id => id !== documentId)
        : [...previous, documentId]
    )
  }

  const sendMessage = async () => {
    const trimmedQuestion = question.trim()

    if (!trimmedQuestion || asking) return

    if (selectedDocumentIds.length === 0) {
      setError('Please select at least one processed PDF first.')
      setActivePage('Documents')
      return
    }

    setError('')
    setQuestion('')

    const userMessage = {
      id: Date.now(),
      role: 'user',
      content: trimmedQuestion
    }

    setMessages(previous => [...previous, userMessage])
    setAsking(true)

    try {
      const response = await api.post('/api/chat/ask', {
        question: trimmedQuestion,
        document_ids: selectedDocumentIds,
        top_k: 5
      })

      const assistantMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content: response.data.answer,
        sources: response.data.sources || [],
        model: response.data.model_name
      }

      setMessages(previous => [...previous, assistantMessage])
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        err.message ||
        'Something went wrong while generating the answer.'

      setMessages(previous => [
        ...previous,
        {
          id: Date.now() + 1,
          role: 'assistant',
          content: `Unable to generate an answer: ${message}`,
          sources: [],
          failed: true
        }
      ])
    } finally {
      setAsking(false)
    }
  }

  const handleKeyDown = event => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage()
    }
  }

  const readyDocuments = documents.filter(doc => doc.status === 'ready')
  const totalChunks = documents.reduce(
    (sum, doc) => sum + (doc.total_chunks || 0),
    0
  )

  const filteredDocuments = documents.filter(doc =>
    (doc.original_filename || '')
      .toLowerCase()
      .includes(searchTerm.toLowerCase())
  )

  const formatSize = bytes => {
    if (!bytes) return ''
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  }

  const renderDashboard = () => (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">OVERVIEW</p>
          <h1>Dashboard</h1>
          <p className="page-subtitle">
            Your document intelligence workspace at a glance.
          </p>
        </div>
        <button className="primary-button" onClick={() => setActivePage('Documents')}>
          <Plus size={18} /> Add documents
        </button>
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon purple"><FileText size={21} /></div>
          <p>Total documents</p>
          <h2>{documents.length}</h2>
          <span>Documents in your library</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon blue"><Database size={21} /></div>
          <p>Processed chunks</p>
          <h2>{totalChunks}</h2>
          <span>Text segments indexed</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon green"><Network size={21} /></div>
          <p>Processed documents</p>
          <h2>{readyDocuments.length}</h2>
          <span>Documents ready for questions</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon orange"><MessageSquare size={21} /></div>
          <p>Questions asked</p>
          <h2>{messages.filter(m => m.role === 'user').length}</h2>
          <span>Questions in this session</span>
        </div>
      </div>

      <div className="dashboard-grid">
        <div className="content-card">
          <div className="card-heading">
            <div>
              <h3>Document workspace</h3>
              <p>Manage your knowledge base.</p>
            </div>
            <Sparkles size={22} className="heading-sparkle" />
          </div>

          <div className="steps-list">
            <div className="step-item">
              <div className="step-number">1</div>
              <div>
                <h4>Upload your documents</h4>
                <p>Add PDF files to your library.</p>
              </div>
              <button className="text-button" onClick={() => setActivePage('Documents')}>
                Open <ChevronRight size={16} />
              </button>
            </div>

            <div className="step-item">
              <div className="step-number">2</div>
              <div>
                <h4>Process knowledge graphs</h4>
                <p>Build document and keyword relationships.</p>
              </div>
              <Network size={19} className="muted-icon" />
            </div>

            <div className="step-item">
              <div className="step-number">3</div>
              <div>
                <h4>Ask questions</h4>
                <p>Get answers grounded in selected PDFs.</p>
              </div>
              <button className="text-button" onClick={() => setActivePage('Chatbot')}>
                Open <ChevronRight size={16} />
              </button>
            </div>
          </div>
        </div>

        <div className="content-card technology-card">
          <div className="card-heading">
            <div>
              <h3>GraphRAG pipeline</h3>
              <p>Core technologies</p>
            </div>
            <BrainCircuit size={23} className="heading-sparkle" />
          </div>

          <div className="technology-list">
            <div><span className="tech-dot purple-dot" /> Document Knowledge Graph</div>
            <div><span className="tech-dot blue-dot" /> FAISS vector retrieval</div>
            <div><span className="tech-dot green-dot" /> YAKE keyword extraction</div>
            <div><span className="tech-dot orange-dot" /> Context-aware retrieval</div>
            <div><span className="tech-dot pink-dot" /> Gemini Flash generation</div>
          </div>
        </div>
      </div>
    </>
  )

  const renderChatbot = () => (
    <>
      <div className="chat-heading">
        <div>
          <p className="eyebrow">YOUR AI WORKSPACE</p>
          <h1>Document Chatbot</h1>
          <p className="page-subtitle">
            Ask questions across your selected documents.
          </p>
        </div>
        <div className="online-indicator">
          <span /> GraphRAG workspace
        </div>
      </div>

      <div className="content-card" style={{ marginBottom: 18 }}>
        <div className="card-heading">
          <div>
            <h3>Selected documents ({selectedDocumentIds.length})</h3>
            <p>Choose processed PDFs in the Documents section.</p>
          </div>
          <button className="text-button" onClick={() => setActivePage('Documents')}>
            Manage <ChevronRight size={16} />
          </button>
        </div>

        {selectedDocumentIds.length === 0 ? (
          <p className="page-subtitle">No documents selected yet.</p>
        ) : (
          <div className="selected-files">
            {readyDocuments
              .filter(doc => selectedDocumentIds.includes(doc.document_id))
              .map(doc => (
                <div className="file-chip" key={doc.document_id}>
                  <FileText size={15} />
                  <span>{doc.original_filename}</span>
                  <button
                    onClick={() => toggleDocument(doc.document_id)}
                    aria-label="Remove selected document"
                  >
                    <X size={14} />
                  </button>
                </div>
              ))}
          </div>
        )}
      </div>

      <div className="chat-layout">
        <div className="chat-main">
          <div className="chat-messages">
            {messages.length === 0 ? (
              <div className="welcome-section">
                <div className="welcome-icon">
                  <BrainCircuit size={32} />
                </div>
                <h2>Ask your documents anything.</h2>
                <p>
                  Select processed PDFs and ask questions. GraphRAG retrieves
                  relevant information from your documents.
                </p>

                <div className="suggestion-grid">
                  {[
                    'Summarize my document',
                    'What are the key concepts?',
                    'Explain the main findings',
                    'What is the proposed methodology?'
                  ].map(suggestion => (
                    <button
                      key={suggestion}
                      className="suggestion-card"
                      onClick={() => setQuestion(suggestion)}
                    >
                      <Sparkles size={16} />
                      <span>{suggestion}</span>
                      <ChevronRight size={16} />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="message-list">
                {messages.map(message => (
                  <div
                    className={`message-row ${message.role === 'user' ? 'user-message' : 'assistant-message'}`}
                    key={message.id}
                  >
                    <div className="message-avatar">
                      {message.role === 'user' ? 'Y' : <BrainCircuit size={18} />}
                    </div>
                    <div className="message-content">
                      <span className="message-author">
                        {message.role === 'user' ? 'You' : 'GraphRAG Assistant'}
                      </span>
                      <p style={{ whiteSpace: 'pre-wrap' }}>{message.content}</p>

                      {message.sources?.length > 0 && (
                        <div className="source-list">
                          <strong>Sources</strong>
                          {message.sources.map((source, index) => {
                            const metadata = source.metadata || {}
                            const pages = metadata.page_numbers || []

                            return (
                              <div className="source-item" key={`${source.chunk_id}-${index}`}>
                                <FileText size={15} />
                                <span>
                                  {source.source || metadata.document_name || 'Document'}
                                  {pages.length > 0
                                    ? ` · Page${pages.length > 1 ? 's' : ''} ${pages.join(', ')}`
                                    : ''}
                                  {source.chunk_id ? ` · ${source.chunk_id}` : ''}
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      )}

                      {message.model && (
                        <span className="composer-caption">
                          Generated using {message.model}
                        </span>
                      )}
                    </div>
                  </div>
                ))}

                {asking && (
                  <div className="backend-notice">
                    <RefreshCw size={18} />
                    <div>
                      <strong>Searching your documents...</strong>
                      <p>Retrieving relevant chunks and generating an answer.</p>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="composer-area">
            <div className="composer">
              <textarea
                value={question}
                onChange={event => setQuestion(event.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask a question about your selected PDFs..."
                rows={1}
                disabled={asking}
              />

              <button
                className="send-button"
                onClick={sendMessage}
                disabled={!question.trim() || asking}
                aria-label="Send message"
              >
                {asking ? <RefreshCw size={19} /> : <Send size={19} />}
              </button>
            </div>

            <p className="composer-caption">
              Answers are generated using the selected documents.
            </p>
          </div>
        </div>
      </div>
    </>
  )

  const renderDocuments = () => (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">KNOWLEDGE BASE</p>
          <h1>Documents</h1>
          <p className="page-subtitle">
            Upload and manage your PDF knowledge base.
          </p>
        </div>

        <button className="icon-button" onClick={loadDocuments} title="Refresh documents">
          <RefreshCw size={18} />
        </button>
      </div>

      <div className="upload-panel">
        <div className="upload-icon"><UploadCloud size={30} /></div>
        <h2>Upload your documents</h2>
        <p>
          Select PDF files. The backend will save and process them
          into document-specific GraphRAG indexes.
        </p>

        <label className="primary-button upload-label">
          {uploading ? <RefreshCw size={18} /> : <UploadCloud size={18} />}
          {uploading ? 'Uploading...' : 'Choose PDF files'}
          <input
            type="file"
            accept=".pdf,application/pdf"
            multiple
            onChange={handleUpload}
            hidden
            disabled={uploading}
          />
        </label>
        <span className="upload-caption">PDF files only</span>
      </div>

      <div className="library-heading">
        <div>
          <h3>Document library</h3>
          <p>{documents.length} documents stored in your database</p>
        </div>
        <div className="search-box">
          <Search size={17} />
          <input
            value={searchTerm}
            onChange={event => setSearchTerm(event.target.value)}
            placeholder="Search documents"
          />
        </div>
      </div>

      {loadingDocuments && documents.length === 0 ? (
        <div className="empty-library">
          <RefreshCw size={30} />
          <p>Loading documents...</p>
        </div>
      ) : filteredDocuments.length === 0 ? (
        <div className="empty-library">
          <FolderOpen size={34} />
          <h3>No documents found</h3>
          <p>Upload a PDF to get started.</p>
        </div>
      ) : (
        <div className="document-list">
          {filteredDocuments.map(doc => {
            const isReady = doc.status === 'ready'
            const isSelected = selectedDocumentIds.includes(doc.document_id)

            return (
              <div className="document-row" key={doc.document_id}>
                <div className="document-file-icon">
                  <FileText size={22} />
                </div>

                <div className="document-info">
                  <strong>{doc.original_filename}</strong>
                  <span>
                    {doc.total_pages || 0} pages · {doc.total_chunks || 0} chunks
                  </span>
                  {doc.error_message && (
                    <span className="error-text">{doc.error_message}</span>
                  )}
                </div>

                <span className={`status-badge ${isReady ? 'ready' : doc.status === 'failed' ? 'failed' : 'pending'}`}>
                  {isReady ? <CheckCircle2 size={14} /> : <Clock3 size={14} />}
                  {doc.status}
                </span>

                <button
                  className={`text-button ${isSelected ? 'active' : ''}`}
                  disabled={!isReady}
                  onClick={() => toggleDocument(doc.document_id)}
                >
                  {isSelected ? 'Selected' : isReady ? 'Select' : 'Unavailable'}
                </button>
              </div>
            )
          })}
        </div>
      )}

      <div className="info-banner">
        <Sparkles size={19} />
        <div>
          <strong>Document processing</strong>
          <p>
            Uploaded documents are processed by the backend.
            Only documents with Ready status can be selected for questions.
          </p>
        </div>
      </div>
    </>
  )

  const renderKnowledgeGraph = () => (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">DOCUMENT INTELLIGENCE</p>
          <h1>Knowledge Graph</h1>
          <p className="page-subtitle">
            Explore document, section, chunk and keyword relationships.
          </p>
        </div>
      </div>

      <div className="graph-placeholder">
        <div className="graph-art">
          <div className="graph-node main-node"><BrainCircuit size={28} /></div>
          <div className="graph-node node-one"><FileText size={19} /></div>
          <div className="graph-node node-two"><Network size={19} /></div>
          <div className="graph-node node-three"><Database size={19} /></div>
          <div className="graph-node node-four"><Sparkles size={19} /></div>
          <div className="graph-line line-one" />
          <div className="graph-line line-two" />
          <div className="graph-line line-three" />
          <div className="graph-line line-four" />
        </div>
        <h2>Knowledge graph visualization</h2>
        <p>
          Graph artifacts are generated during ingestion.
          Interactive graph visualization is not connected yet.
        </p>
        <button className="primary-button" onClick={() => setActivePage('Documents')}>
          <Plus size={18} /> View documents
        </button>
      </div>
    </>
  )

  const renderSettings = () => (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">PREFERENCES</p>
          <h1>Settings</h1>
          <p className="page-subtitle">
            Application configuration and system information.
          </p>
        </div>
      </div>

      <div className="content-card settings-card">
        <h3>GraphRAG configuration</h3>

        <div className="settings-row">
          <div>
            <strong>Embedding model</strong>
            <p>Sentence Transformers · all-MiniLM-L6-v2</p>
          </div>
          <CheckCircle2 size={20} className="success-icon" />
        </div>

        <div className="settings-row">
          <div>
            <strong>Vector database</strong>
            <p>FAISS local vector index</p>
          </div>
          <CheckCircle2 size={20} className="success-icon" />
        </div>

        <div className="settings-row">
          <div>
            <strong>Keyword extraction</strong>
            <p>YAKE keyword extraction</p>
          </div>
          <CheckCircle2 size={20} className="success-icon" />
        </div>

        <div className="settings-row">
          <div>
            <strong>Backend API</strong>
            <p>{API}</p>
          </div>
          <CheckCircle2 size={20} className="success-icon" />
        </div>

        <div className="settings-row">
          <div>
            <strong>Answer generation</strong>
            <p>Gemini Flash · API key required in backend environment</p>
          </div>
          <Clock3 size={20} className="muted-icon" />
        </div>
      </div>
    </>
  )

  const renderPage = () => {
    switch (activePage) {
      case 'Dashboard':
        return renderDashboard()
      case 'Chatbot':
        return renderChatbot()
      case 'Documents':
        return renderDocuments()
      case 'Knowledge Graph':
        return renderKnowledgeGraph()
      case 'Settings':
        return renderSettings()
      default:
        return renderChatbot()
    }
  }

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <aside className="sidebar">
          <div className="brand">
            <div className="brand-icon"><BrainCircuit size={24} /></div>
            <div>
              <h2>Graph<span>RAG</span></h2>
              <p>DOCUMENT INTELLIGENCE</p>
            </div>
            <button
              className="sidebar-close"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close sidebar"
            >
              <PanelLeftClose size={18} />
            </button>
          </div>

          <div className="workspace-label">WORKSPACE</div>

          <nav className="sidebar-nav">
            {navigation.map(({ name, icon: Icon }) => (
              <button
                key={name}
                className={`nav-item ${activePage === name ? 'active' : ''}`}
                onClick={() => setActivePage(name)}
              >
                <Icon size={19} />
                <span>{name}</span>
                {activePage === name && <span className="active-indicator" />}
              </button>
            ))}
          </nav>

          <div className="sidebar-bottom">
            <div className="sidebar-status">
              <div className="status-icon"><Database size={18} /></div>
              <div>
                <strong>Local workspace</strong>
                <span>FastAPI connected</span>
              </div>
              <span className="status-dot" />
            </div>

            <div className="profile">
              <div className="profile-avatar">G</div>
              <div>
                <strong>My Workspace</strong>
                <span>Personal account</span>
              </div>
              <Settings size={17} />
            </div>
          </div>
        </aside>
      )}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                className="icon-button"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
              >
                <Menu size={20} />
              </button>
            )}

            <div className="breadcrumb">
              Workspace <ChevronRight size={15} />
              <strong>{activePage}</strong>
            </div>
          </div>

          <div className="topbar-right">
            <span className="environment-label">
              <span className="status-dot" /> Local environment
            </span>
            <button className="icon-button" onClick={loadDocuments} aria-label="Refresh">
              <Bell size={19} />
            </button>
          </div>
        </header>

        <section className="page-content" key={activePage}>
          {error && (
            <div className="info-banner" style={{ marginBottom: 16 }}>
              <AlertCircle size={19} />
              <div>
                <strong>Something needs attention</strong>
                <p>{error}</p>
              </div>
              <button className="icon-button" onClick={() => setError('')}>
                <X size={17} />
              </button>
            </div>
          )}

          {success && (
            <div className="info-banner" style={{ marginBottom: 16 }}>
              <CheckCircle2 size={19} />
              <div>
                <strong>Success</strong>
                <p>{success}</p>
              </div>
              <button className="icon-button" onClick={() => setSuccess('')}>
                <X size={17} />
              </button>
            </div>
          )}

          {renderPage()}
        </section>
      </main>
    </div>
  )
}

export default App
