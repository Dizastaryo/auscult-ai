import Foundation
import Observation

/// One chat with the assistant: messages, what is being sent, the open request for recordings and the files attached to it.
@MainActor @Observable
public final class ChatModel {
    public enum Busy: Equatable {
        case starting
        case sending                          // the assistant is writing
        case analyzing(files: Int)            // the models are listening
        case explaining                       // the verdict is shown; the assistant weighs it with what the person told
    }

    public struct Notice: Equatable, Identifiable {
        public var id = UUID()
        public var text: String
        public var howTo: Bool = false        // offer "Как записать"
        public var offline: Bool = false
        public var retry: Bool = false        // offer "Повторить": the chat itself did not open

        public init(text: String, howTo: Bool = false, offline: Bool = false, retry: Bool = false) {
            self.text = text
            self.howTo = howTo
            self.offline = offline
            self.retry = retry
        }
    }

    public private(set) var chatId: String?
    public private(set) var messages: [Message] = []
    public private(set) var pending: Pending?
    public private(set) var busy: Busy?
    public var notice: Notice?
    public var draft = ""
    public private(set) var attachments: [Site: Attachment] = [:]
    public private(set) var attachProblems: [Site: AudioInfo.Problem] = [:]
    public private(set) var picked: [String] = []           // chosen options of the open multiple-choice question
    public private(set) var outbox: [OutgoingFile] = []     // files under the input, sent with the next message

    public var onUnauthorized: () -> Void = {}
    public var onChanged: () -> Void = {}                   // history needs a refresh
    private let api: API
    private var localId = -1

    public init(api: API) { self.api = api }

    public func reset() {
        chatId = nil
        messages = []
        pending = nil
        busy = nil
        notice = nil
        draft = ""
        outbox = []
        clearAttachments()
    }

    // ---------- opening

    public func startNew() async {
        reset()
        busy = .starting
        defer { if busy == .starting { busy = nil } }
        do {
            let c = try await api.newChat()
            apply(c)
        } catch {
            fail(error)
        }
    }

    public func open(_ id: String) async {
        guard id != chatId else { return }
        reset()
        busy = .starting
        defer { if busy == .starting { busy = nil } }
        do {
            apply(try await api.chat(id))
        } catch {
            fail(error)
        }
    }

    /// Back in the app: what the server finished meanwhile (a verdict computed while the phone slept, an answer whose connection
    /// broke) appears without reopening the chat. Never while something is being sent: nothing typed or attached is touched.
    public func reload() async {
        guard let id = chatId, busy == nil, let c = try? await api.chat(id), chatId == id, busy == nil else { return }
        if c.messages.count != messages.count || c.pending != pending {
            messages = c.messages
            pending = c.pending
            if notice?.offline == true { notice = nil }
        }
    }

    private func apply(_ c: ChatDetail) {
        chatId = c.id
        messages = c.messages
        pending = c.pending
    }

    // ---------- talking

    public var canSend: Bool {
        busy == nil && chatId != nil && (!draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !outbox.isEmpty)
    }

    public func sendDraft() async {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        if !outbox.isEmpty { await sendFiles(text); return }
        guard !text.isEmpty else { return }
        draft = ""
        await send(text)
    }

    // ---------- files straight into the chat (the paperclip)

    /// Files picked with the paperclip wait under the input. A file that is surely not usable is not added: the reason is shown.
    public func addToOutbox(_ files: [(name: String, data: Data)]) {
        var problems: [String] = []
        for f in files {
            guard outbox.count < 4 else { problems.append(L("за раз можно отправить до 4 записей")); break }
            let (info, problem) = AudioInfo.check(f.data)
            if let problem { problems.append("\(f.name): \(problem.text)"); continue }
            outbox.append(OutgoingFile(name: f.name, data: f.data, info: info))
        }
        if !problems.isEmpty { notice = Notice(text: problems.joined(separator: "\n"), howTo: true) }
    }

    public func removeFromOutbox(_ id: UUID) { outbox.removeAll { $0.id == id } }

    /// The files leave the input at once and stand in the chat as the person's message, as a typed message does; the server's answer
    /// replaces it with what it found in each file. If sending fails, the files and the text come back under the input.
    private func sendFiles(_ text: String) async {
        guard let id = chatId, busy == nil, !outbox.isEmpty else { return }
        let files = outbox
        let shown = SentFiles(files: files.map {
            SentFiles.File(fileId: $0.id.uuidString, name: $0.name, seconds: $0.info?.seconds, point: Texts.site(fromFileName: $0.name),
                           problem: nil, compressed: $0.info?.format.lossy)
        })
        let mine = Message(id: nextLocalId(), role: "user", kind: .files, text: text.isEmpty ? nil : text, data: JSONValue.from(shown),
                           createdAt: Date())
        messages.append(mine)
        outbox = []
        draft = ""
        busy = .sending
        defer { if chatId == id { busy = nil } }
        do {
            let new = try await api.sendFiles(files, text: text, in: id)
            guard chatId == id else { return }      // the person moved to another chat: the answer stays in its own
            replace(local: mine.id, with: new)
            await refreshPending()
            onChanged()
        } catch {
            guard chatId == id else { return }
            messages.removeAll { $0.id == mine.id }
            outbox = files
            if draft.isEmpty { draft = text }
            fail(error)
        }
    }

    /// `analyzing`: the answer starts an analysis (a name under "Чьи это записи?"), so the screen shows the models at work.
    public func send(_ text: String, analyzing files: Int? = nil) async {
        guard let id = chatId, busy == nil else { return }
        let mine = Message(id: nextLocalId(), role: "user", kind: .text, text: text, data: nil, createdAt: Date())
        messages.append(mine)
        picked = []
        busy = files.map { .analyzing(files: $0) } ?? .sending
        defer { if chatId == id { busy = nil } }
        do {
            let out = try await api.say(text, in: id)
            guard chatId == id else { return }
            replace(local: mine.id, with: out.messages)
            await refreshPending()
            onChanged()
            if out.explain == true { await explainVerdict(in: id) }
        } catch {
            guard chatId == id else { return }
            messages.removeAll { $0.id == mine.id }
            if draft.isEmpty && files == nil { draft = text }        // nothing typed is lost (a tapped button stays under the question)
            fail(error)
        }
    }

    /// The verdict is on the screen; now the assistant weighs it with what the person told and gives the plan.
    private func explainVerdict(in id: String) async {
        busy = .explaining
        do {
            let words = try await api.explain(in: id)
            guard chatId == id else { return }
            messages.append(contentsOf: words)
            onChanged()
        } catch {
            guard chatId == id else { return }
            if (error as? APIError)?.isUnauthorized == true { onUnauthorized(); return }
            notice = Notice(text: L("Вердикт готов, а пояснение помощника не загрузилось. Спросите его в чате."), offline: (error as? APIError) == .offline)
        }
    }

    /// The open question with buttons: the last item of the chat, if it is one.
    public var openChoices: Message? {
        guard busy == nil, let last = messages.last, last.kind == .choices else { return nil }
        return last
    }

    public func tap(_ option: String) async {
        guard let m = openChoices, let c = m.choices else { return }
        if let target = c.whose?[option], target != "other" {
            await send(option, analyzing: waitingFiles)
            return
        }
        if !c.multiple || isWayOut(option) {
            await send(option)
            return
        }
        if picked.contains(option) { picked.removeAll { $0 == option } } else { picked.append(option) }
    }

    public func confirmPicked() async {
        guard !picked.isEmpty else { return }
        await send(picked.joined(separator: ", "))
    }

    /// Files sent with the paperclip that wait for "Чьи это записи?": those of the last files message that the server could take.
    private var waitingFiles: Int {
        let last = messages.last(where: { $0.kind == .files })?.sentFiles?.files ?? []
        return max(1, last.filter { $0.problem == nil }.count)
    }

    private func isWayOut(_ option: String) -> Bool {
        let o = option.lowercased()
        return ["ничего", "ешқайсы", "ештеңе"].contains { o.contains($0) } || o.hasPrefix("нет") || o.hasPrefix("жоқ")
    }

    /// Fixed suggestions over the input when there is no question with buttons.
    public var suggestions: [String] {
        guard busy == nil, openChoices == nil, chatId != nil else { return [] }
        if !messages.contains(where: \.isMine) {
            return [L("Проверить ребёнка"), L("Проверить себя"), L("Беспокоит сердце"), L("Что нужно для проверки?"), L("Насколько это точно?")]
        }
        if let last = messages.last(where: { $0.kind == .analysis }), [.analysis, .text, .plan].contains(messages.last?.kind),
           !messages.suffix(from: messages.lastIndex(of: last)!).contains(where: \.isMine) {
            let plan = messages.last?.kind == .plan && !(messages.last?.plan?.tests.isEmpty ?? true)
            let why = plan ? L("Зачем эти обследования?") : L("Что делать дальше?")
            return last.card?.verdict == .noSigns ? [why, L("Проверить ещё кого-то")] : [L("Это опасно?"), why, L("Проверить ещё кого-то")]
        }
        return []
    }

    // ---------- recordings

    /// The card for recordings that is still waiting for files.
    public var activeRequest: (message: Message, request: RecordRequest)? {
        guard let p = pending else { return nil }
        guard let i = messages.lastIndex(where: { $0.kind == .recordRequest && $0.recordRequest?.personId == p.personId }) else { return nil }
        if messages[(i + 1)...].contains(where: { $0.kind == .recordings }) { return nil }
        return (messages[i], messages[i].recordRequest!)
    }

    public func attach(_ site: Site, fileName: String, data: Data) {
        let (info, problem) = AudioInfo.check(data)
        if let problem {
            attachProblems[site] = problem
            attachments[site] = nil
            notice = Notice(text: "\(Texts.siteName(site)): \(problem.text)", howTo: true)
        } else {
            attachProblems[site] = nil
            attachments[site] = Attachment(site: site, fileName: fileName, data: data, info: info)
        }
    }

    /// Several files at once: each goes to the point written in its name, the rest fill the free points in order.
    public func attach(files: [(name: String, data: Data)]) {
        guard let request = activeRequest?.request, !files.isEmpty else { return }
        var taken = Set<Site>()
        var rest: [(name: String, data: Data)] = []
        for f in files {
            if let s = Texts.site(fromFileName: f.name), request.sites.contains(s), !taken.contains(s) {
                taken.insert(s)
                attach(s, fileName: f.name, data: f.data)
            } else {
                rest.append(f)
            }
        }
        var free = request.sites.filter { attachments[$0] == nil && !taken.contains($0) }
        for (i, f) in rest.enumerated() {
            guard !free.isEmpty else {
                notice = Notice(text: L("Точек всего {0}: {1} {2} не поместились.", request.sites.count, rest.count - i, Texts.plural(rest.count - i, "файл", "файла", "файлов")))
                return
            }
            attach(free.removeFirst(), fileName: f.name, data: f.data)
        }
    }

    public func detach(_ site: Site) {
        attachments[site] = nil
        attachProblems[site] = nil
    }

    private func clearAttachments() {
        attachments = [:]
        attachProblems = [:]
        picked = []
    }

    public var canUpload: Bool { busy == nil && activeRequest != nil && !attachments.isEmpty }

    public func upload() async {
        guard let id = chatId, canUpload else { return }
        let files = Array(attachments.values)
        busy = .analyzing(files: files.count)
        defer { if chatId == id { busy = nil } }
        do {
            let new = try await api.upload(files, in: id)
            guard chatId == id else { return }
            messages.append(contentsOf: new)
            clearAttachments()
            await refreshPending()
            onChanged()
        } catch let e as APIError {
            guard chatId == id else { return }
            busy = nil
            if case .server(_, let code, _) = e, ["no_request"].contains(code) { await refreshPending() }
            let recording = ["unreadable_audio", "no_usable_recording", "not_heart", "sample_rate_too_low", "too_long", "file_too_large"].contains(e.code)
            if e.isUnauthorized { onUnauthorized(); return }
            notice = Notice(text: e.message, howTo: recording, offline: e == .offline)
            return
        } catch {
            guard chatId == id else { return }
            busy = nil
            notice = Notice(text: APIError.offline.message, offline: true)
            return
        }
        // the verdict is on the screen; now the assistant writes its explanation and the plan
        await explainVerdict(in: id)
    }

    /// Whom this chat is about, for the header: the person of the latest recording request or result.
    public var subject: (name: String, model: String)? {
        for m in messages.reversed() {
            if let r = m.recordRequest { return (r.person, r.model) }
            if let c = m.card { return (c.person, c.model) }
            if let p = m.person { return (p.name, p.model) }
        }
        return nil
    }

    /// "Записать ещё раз" under an unclear verdict: a new card for the same person, without retelling anything.
    public func recheck(personId: String) async {
        guard let id = chatId, busy == nil else { return }
        busy = .sending
        defer { if chatId == id { busy = nil } }
        do {
            let new = try await api.check(personId: personId, symptoms: [], in: id)
            guard chatId == id else { return }
            messages.append(contentsOf: new)
            await refreshPending()
            onChanged()
        } catch {
            guard chatId == id else { return }
            fail(error)
        }
    }

    /// Start a check from a button (works also when the assistant is switched off on the server).
    public func check(person: Person, symptoms: [String] = []) async {
        guard let id = chatId, busy == nil else { return }
        busy = .sending
        defer { if chatId == id { busy = nil } }
        do {
            let new = try await api.check(personId: person.id, symptoms: symptoms, in: id)
            guard chatId == id else { return }
            messages.append(contentsOf: new)
            await refreshPending()
            onChanged()
        } catch {
            guard chatId == id else { return }
            fail(error)
        }
    }

    // ---------- helpers

    private func refreshPending() async {
        guard let id = chatId, let c = try? await api.chat(id) else { return }
        pending = c.pending
    }

    private func replace(local: Int, with new: [Message]) {
        if let i = messages.firstIndex(where: { $0.id == local }) {
            messages.remove(at: i)
            messages.insert(contentsOf: new, at: i)
        } else {
            messages.append(contentsOf: new)
        }
    }

    private func nextLocalId() -> Int {
        localId -= 1
        return localId
    }

    private func fail(_ error: Error) {
        let e = error as? APIError ?? .offline
        if e.isUnauthorized { onUnauthorized(); return }
        notice = Notice(text: chatId == nil && e == .offline ? L("Нет связи с сервером. Чат не открылся.") : e.message,
                        offline: e == .offline, retry: chatId == nil)
    }

    /// "Повторить" under a chat that did not open.
    public func retry() async {
        notice = nil
        if chatId == nil { await startNew() }
    }

    /// The message to scroll to when new ones arrive: a fresh verdict card, otherwise the end.
    public var anchor: Int? {
        if let card = messages.last(where: { $0.kind == .analysis || $0.kind == .urgent }),
           messages.suffix(3).contains(where: { $0.id == card.id }) {
            return card.id
        }
        return messages.last?.id
    }
}

/// The history in the menu: chats grouped by day, newest first, with search.
@MainActor @Observable
public final class HistoryModel {
    public struct Group: Identifiable, Equatable {
        public var id: String { title }
        public var title: String
        public var chats: [ChatSummary]
    }

    public private(set) var chats: [ChatSummary] = []
    public var query = ""
    public var onUnauthorized: () -> Void = {}
    private let api: API

    public init(api: API) { self.api = api }

    public func reset() { chats = []; query = "" }

    public func refresh() async {
        do {
            chats = try await api.chats()
        } catch let e as APIError where e.isUnauthorized {
            onUnauthorized()
        } catch {}
    }

    public func groups(now: Date = Date()) -> [Group] {
        let q = query.trimmingCharacters(in: .whitespaces).lowercased()
        let shown = q.isEmpty ? chats : chats.filter { ($0.title + " " + ($0.person ?? "")).lowercased().contains(q) }
        var out: [Group] = []
        for c in shown.sorted(by: { $0.updatedAt > $1.updatedAt }) {
            let g = Texts.historyGroup(c.updatedAt, now: now)
            if out.last?.title == g { out[out.count - 1].chats.append(c) } else { out.append(Group(title: g, chats: [c])) }
        }
        return out
    }

    public func delete(_ id: String) async {
        chats.removeAll { $0.id == id }
        try? await api.deleteChat(id)
    }

    public static func subtitle(_ c: ChatSummary) -> String {
        "\(Texts.historyLabel(c.verdict)) · \(Texts.time(c.updatedAt))"
    }
}

/// Profile: the account, the family, keeping recordings, Face ID.
@MainActor @Observable
public final class ProfileModel {
    public private(set) var user: User?
    public private(set) var people: [Person] = []
    public var error: String?
    public var onUnauthorized: () -> Void = {}
    private let api: API

    public init(api: API) { self.api = api }

    public func set(_ me: Me) {
        user = me.user
        people = me.people
    }

    public func reset() { user = nil; people = []; error = nil }

    public func refresh() async {
        await run { self.set(try await self.api.me()) }
    }

    public func save(_ draft: PersonDraft, id: String?) async -> Bool {
        var ok = false
        await run {
            let p = id == nil ? try await self.api.addPerson(draft) : try await self.api.editPerson(id!, draft)
            if let i = self.people.firstIndex(where: { $0.id == p.id }) { self.people[i] = p } else { self.people.append(p) }
            ok = true
        }
        return ok
    }

    public func remove(_ id: String) async {
        await run {
            try await self.api.removePerson(id)
            self.people.removeAll { $0.id == id }
        }
    }

    public func setKeepAudio(_ on: Bool) async {
        await run { self.user = try await self.api.updateMe(keepAudio: on) }
    }

    public func rename(_ name: String) async {
        await run { self.user = try await self.api.updateMe(name: name) }
    }

    /// The name shown in the menu: the account's, else the "self" member's.
    public var displayName: String {
        user?.name ?? people.first(where: \.isSelf)?.name ?? L("Мой профиль")
    }

    private func run(_ f: () async throws -> Void) async {
        error = nil
        do {
            try await f()
        } catch let e as APIError {
            if e.isUnauthorized { onUnauthorized() } else { error = e.message }
        } catch {
            self.error = APIError.offline.message
        }
    }
}

/// A result on its own screen: everything for the detail view and the doctor's report, and kept recordings for listening.
@MainActor @Observable
public final class ResultModel {
    public private(set) var detail: ResultDetail?
    public private(set) var error: String?
    public private(set) var audio: [Int: Data] = [:]
    private let api: API
    public let id: String

    public init(api: API, id: String) {
        self.api = api
        self.id = id
    }

    public func load() async {
        do {
            detail = try await api.result(id)
        } catch {
            self.error = (error as? APIError ?? .offline).message
        }
    }

    public func audio(_ index: Int) async -> Data? {
        if let d = audio[index] { return d }
        guard detail?.audio == true, let d = try? await api.audio(result: id, index: index) else { return nil }
        audio[index] = d
        return d
    }
}
