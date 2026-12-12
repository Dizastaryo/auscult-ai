import AuscultKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

/// Where the signed-in person is: the chat, a page pushed over it, the menu, the "how to record" sheet.
@MainActor @Observable
final class Router {
    enum Route: Hashable { case profile, about, result(String), report(String), legal(String) }
    /// Files for the open request (one point, or several at once, each finding its point by name), or straight into the chat.
    enum Import: Equatable { case site(Site), any, chat }
    var path: [Route] = []
    var drawer = false
    var howTo = false
    var importing: Import?                    // a button asked for files; the chat screen opens the picker and clears this

    func pick(_ target: Import) {
        importing = target
    }
}

struct MainView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.scenePhase) private var phase
    @State private var router = Router()
    @Namespace private var zoom

    var body: some View {
        @Bindable var router = router
        NavigationStack(path: $router.path) {
            ChatScreen()
                .toolbar(.hidden, for: .navigationBar)
                .navigationDestination(for: Router.Route.self) { route in
                  Group {
                    switch route {
                    case .profile: ProfileView()
                    case .about: AboutView()
                    case .result(let id): ResultView(id: id).zoomFrom("card-\(id)", in: zoom)
                    case .report(let id): ReportView(id: id)
                    case .legal(let id): LegalView(document: Legal.all.first { $0.id == id } ?? Legal.terms)
                    }
                  }
                  .toolbarRole(.editor)        // the back button is a bare chevron: the system's «Назад» would ignore the app's language
                }
        }
        .environment(\.zoomNamespace, zoom)
        .overlay { DrawerView().allowsHitTesting(router.drawer) }
        .sheet(isPresented: $router.howTo) { HowToSheet().presentationDetents([.large]).presentationDragIndicator(.visible) }
        .environment(router)
        .task { await demoRoute() }
        .onChange(of: phase) { _, now in
            if now == .active { Task { await app.chat.reload(); await app.history.refresh() } }
        }
    }

    /// Screenshots in CI open a given screen right away (after the launch has opened its new chat).
    private func demoRoute() async {
        guard let screen = Demo.screen else { return }
        try? await Task.sleep(nanoseconds: 1_200_000_000)
        switch screen {
        case "drawer": router.drawer = true
        case "profile": router.path = [.profile]
        case "about": router.path = [.about]
        case "howto": router.howTo = true
        case "result": router.path = [.result("res-alia")]
        case "report": router.path = [.result("res-alia"), .report("res-alia")]
        case "history": await app.chat.open("h1")
        case "adult": await app.chat.open("h2")
        case "urgent": await app.chat.open("h5")
        default: break
        }
    }
}

// ---------- the chat

struct ChatScreen: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    @FocusState private var typing: Bool
    @State private var picking = false                    // a plain flag, like seeu's: the picker is shown while it is true
    @State private var target: Router.Import = .chat      // what the files are for; set before the picker opens, never while
    @State private var reading = false

    var body: some View {
        let chat = app.chat
        VStack(spacing: 0) {
            TopBar(subtitle: chat.subject.map { L("{0} · {1} модель", $0.name, $0.model) } ?? L("ИИ-проверка сердца"),
                   menu: { typing = false; withAnimation(.spring(duration: 0.35)) { router.drawer = true } },
                   new: { Task { await chat.startNew() } })
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        ForEach(chat.messages) { m in
                            MessageView(message: m).id(m.id)
                        }
                        switch chat.busy {
                        case .sending: TypingRow().id("busy")
                        case .explaining: TypingRow(text: L("Сопоставляю результат с вашими ответами и составляю план…")).id("busy")
                        case .analyzing(let n): AIRow { AnalysisProgress(files: n) }.id("busy")
                        case .starting: ProgressView().frame(maxWidth: .infinity).padding(.top, 40).id("busy")
                        case nil: EmptyView()
                        }
                    }
                    .padding(.horizontal, 20).padding(.top, 8).padding(.bottom, 16)
                }
                .scrollDismissesKeyboard(.interactively)
                .defaultScrollAnchor(.bottom)
                .onChange(of: chat.messages.count) { _, _ in scroll(proxy) }
                .onChange(of: chat.busy) { _, now in if now != nil { withAnimation { proxy.scrollTo("busy", anchor: .bottom) } } }
            }
            Footer(typing: $typing)
        }
        .background(Palette.paper.ignoresSafeArea())
        .sensoryFeedback(.impact(weight: .light), trigger: chat.messages.filter(\.isMine).count)
        .sensoryFeedback(.success, trigger: chat.messages.last(where: { $0.kind == .analysis })?.id)
        // A request from a button (the paperclip, «Выбрать файлы сразу», «+ Файл» at a point) opens the picker. Its settings are the
        // same every time: any file (WAV or FLAC is checked after picking, with words a person understands), several at once.
        .onChange(of: router.importing) { _, request in
            guard let request else { return }
            router.importing = nil
            target = request
            picking = true
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.data], allowsMultipleSelection: true) { result in
            guard case .success(let urls) = result, !urls.isEmpty else { return }
            let goal = target
            reading = true
            Task {
                // read off the main thread: a coordinated read there can wait for ever, and then «Открыть» seems to do nothing
                let files = await FileReading.readAll(urls)
                reading = false
                deliver(files, of: urls.count, to: goal)
            }
        }
        .overlay(alignment: .bottom) {
            if reading {
                HStack(spacing: 8) { ProgressView(); Text(L("Открываю файлы…")).font(Typo.sans(14)) }
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .background(Palette.card, in: Capsule()).shadow(color: Palette.shadow.opacity(0.12), radius: 10, y: 4)
                    .padding(.bottom, 90)
                    .transition(.opacity)
            }
        }
    }

    private func deliver(_ files: [(name: String, data: Data)], of asked: Int, to goal: Router.Import) {
        let chat = app.chat
        if files.count < asked {
            let n = asked - files.count
            chat.notice = ChatModel.Notice(text: L("Не удалось открыть {0} {1}. Если он в iCloud, сначала скачайте его в «Файлах» и попробуйте ещё раз.", n, Texts.plural(n, "файл", "файла", "файлов")), howTo: true)
        }
        guard !files.isEmpty else { return }
        switch goal {
        case .site(let site):
            chat.attach(site, fileName: files[0].name, data: files[0].data)
            if files.count > 1 { chat.attach(files: Array(files.dropFirst())) }     // more than one picked: the rest fill free points
        case .any:
            chat.attach(files: files)
        case .chat:
            if chat.activeRequest != nil { chat.attach(files: files) } else { chat.addToOutbox(files) }
        }
    }

    /// A new verdict: the screen stops at the start of the card, not at the end of the text under it.
    private func scroll(_ proxy: ScrollViewProxy) {
        guard let anchor = app.chat.anchor else { return }
        let card = app.chat.messages.first { $0.id == anchor }?.kind
        withAnimation(.easeOut(duration: 0.35)) {
            proxy.scrollTo(anchor, anchor: card == .analysis || card == .urgent ? .top : .bottom)
        }
    }
}

private struct TopBar: View {
    var subtitle: String = L("ИИ-проверка сердца")
    let menu: () -> Void
    let new: () -> Void
    var body: some View {
        HStack {
            IconButton(symbol: "line.3.horizontal", label: L("Меню"), action: menu)
            Spacer()
            VStack(spacing: 0) {
                Text("Tyńda").font(Typo.serifItalic(20)).foregroundStyle(Palette.ink)
                Text(subtitle).font(Typo.sans(11, relativeTo: .caption2)).tracking(0.3).foregroundStyle(Palette.ink3).lineLimit(1)
                    .contentTransition(.opacity).animation(.easeInOut, value: subtitle)
            }
            Spacer()
            IconButton(symbol: "square.and.pencil", label: L("Новая проверка"), action: new)
        }
        .padding(.horizontal, 8).frame(height: 52)
    }
}

/// Under the messages: a notice, the suggestions or the "done" button of a multiple choice, the input.
private struct Footer: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    var typing: FocusState<Bool>.Binding

    var body: some View {
        @Bindable var chat = app.chat
        VStack(spacing: 8) {
            if let n = chat.notice {
                HStack(alignment: .center, spacing: 12) {
                    Image(systemName: n.offline ? "wifi.slash" : "exclamationmark.circle").font(.system(size: 18))
                    Text(n.text).font(Typo.sans(14)).fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    if n.retry { Button(L("Повторить")) { Task { await chat.retry() } }.font(Typo.sans(14, .semibold)) }
                    if n.howTo { Button(L("Как записать")) { router.howTo = true }.font(Typo.sans(14, .semibold)) }
                    Button { chat.notice = nil } label: { Image(systemName: "xmark").font(.system(size: 13, weight: .semibold)).frame(width: 32, height: 32) }
                        .accessibilityLabel(L("Закрыть"))
                }
                .foregroundStyle(n.offline ? Palette.paper : Color(hex: 0x7A3810))
                .tint(n.offline ? Palette.paper : Palette.brand)
                .padding(.leading, 16).padding(.trailing, 6).padding(.vertical, 8)
                .background(n.offline ? Palette.ink : Palette.signs.opacity(0.1), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .padding(.horizontal, 12)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
            if !chat.picked.isEmpty, chat.openChoices != nil {
                HStack {
                    Button { Task { await chat.confirmPicked() } } label: { Label(L("Готово, дальше"), systemImage: "chevron.right").labelStyle(TrailingIcon()) }
                        .buttonStyle(ChipStyle(on: true))
                    Spacer()
                }
                .padding(.horizontal, 20)
            } else if !chat.suggestions.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(chat.suggestions, id: \.self) { s in
                            Button(s) { Task { await suggestion(s) } }.buttonStyle(ChipStyle())
                        }
                    }
                    .padding(.horizontal, 20)
                }
            }
            if !chat.outbox.isEmpty { Outbox() }
            HStack(spacing: 4) {
                // always here: recordings can be sent straight into the chat, the assistant asks whose they are and which point
                IconButton(symbol: "paperclip", label: L("Прикрепить записи"), action: {
                    typing.wrappedValue = false
                    router.pick(chat.activeRequest != nil ? .any : .chat)       // an open card is the obvious place for the files
                })
                TextField(!chat.outbox.isEmpty ? L("Чьи записи, из какой точки…") : chat.activeRequest != nil ? L("Вопрос о записи") : L("Сообщение"),
                          text: $chat.draft, axis: .vertical)
                    .font(Typo.sans(16)).lineLimit(1...5).focused(typing)
                    .padding(.vertical, 10)
                Button { Task { await chat.sendDraft() } } label: {
                    Image(systemName: "arrow.up").font(.system(size: 17, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 40, height: 40).background(chat.canSend ? Palette.brand : Palette.ink4, in: Circle())
                }
                .disabled(!chat.canSend).accessibilityLabel(L("Отправить"))
            }
            .padding(6)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).strokeBorder(Palette.line))
            .shadow(color: Palette.shadow.opacity(0.07), radius: 12, y: 6)
            .padding(.horizontal, 12).padding(.bottom, 8)
        }
        .animation(.easeOut(duration: 0.2), value: chat.notice)
        .animation(.easeOut(duration: 0.2), value: chat.outbox)
    }

    private func suggestion(_ s: String) async {
        if s == L("Насколько это точно?") { router.path.append(.about); return }
        if s == L("Проверить ещё кого-то") {
            // one chat is one check of one person: another person starts a chat of their own
            await app.chat.startNew()
            await app.chat.send(L("Хочу проверить другого человека"))
            return
        }
        await app.chat.send(s)
    }
}

/// Files picked with the paperclip, waiting to go with the next message; each can be taken back.
private struct Outbox: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(app.chat.outbox) { f in
                    HStack(spacing: 6) {
                        Image(systemName: "waveform").font(.system(size: 13, weight: .semibold)).foregroundStyle(Palette.brand)
                        VStack(alignment: .leading, spacing: 0) {
                            Text(f.name).font(Typo.sans(13, .medium)).lineLimit(1).truncationMode(.middle)
                            Text(Texts.seconds(f.info?.seconds ?? 0)).font(Typo.mono(11)).foregroundStyle(Palette.ink3)
                        }
                        Button { app.chat.removeFromOutbox(f.id) } label: {
                            Image(systemName: "xmark.circle.fill").font(.system(size: 16)).foregroundStyle(Palette.ink3).frame(width: 44, height: 44)
                        }
                        .accessibilityLabel(L("Убрать {0}", f.name))
                    }
                    .padding(.leading, 12)
                    .frame(maxWidth: 220)
                    .background(Palette.card, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Palette.ink4))
                }
            }
            .padding(.horizontal, 12)
        }
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }
}

struct TrailingIcon: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 6) { configuration.title; configuration.icon.font(.system(size: 12, weight: .bold)) }
    }
}

// ---------- messages

struct AIRow<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Logo(size: 20).frame(width: 30, height: 30)
                .background(Palette.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Palette.line))
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: 0) { content() }.frame(maxWidth: .infinity, alignment: .leading)
        }
        .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: 10)), removal: .opacity))
    }
}

struct MessageView: View {
    @Environment(AppModel.self) private var app
    let message: Message

    var body: some View {
        let m = message
        switch m.kind {
        case .text where m.isMine:
            Mine(text: m.text ?? "")
        case .recordings:
            Mine(text: m.text ?? L("Записи отправлены"), icon: "paperclip")
        case .files:
            SentFilesView(text: m.text, files: m.sentFiles?.files ?? [])
        case .text:
            AIRow { RichText(text: m.text ?? "") }
        case .choices:
            if let c = m.choices, app.chat.openChoices?.id == m.id { ChoicesView(choices: c).padding(.leading, 40) }
        case .person:
            if let p = m.person { PersonNote(person: p).padding(.leading, 40) }
        case .recordRequest:
            if let r = m.recordRequest {
                AIRow { RecordCard(request: r, active: app.chat.activeRequest?.message.id == m.id) }
            }
        case .analysis:
            if let c = m.card { AIRow { ResultCardView(card: c) } }
        case .urgent:
            if let u = m.urgent { AIRow { UrgentCard(reasons: u.reasons) } }
        case .plan:
            if let p = m.plan { AIRow { PlanCard(plan: p) } }
        case .notice, .unknown:
            EmptyView()
        }
    }
}

private struct Mine: View {
    let text: String
    var icon: String?
    var body: some View {
        HStack {
            Spacer(minLength: 48)
            HStack(spacing: 6) {
                Text(text).font(Typo.body)
                if let icon { Image(systemName: icon).font(.system(size: 13)).foregroundStyle(Palette.ink3) }
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
            .background(Palette.paper2, in: UnevenRoundedRectangle(topLeadingRadius: 20, bottomLeadingRadius: 20, bottomTrailingRadius: 6,
                                                                   topTrailingRadius: 20, style: .continuous))
            .textSelection(.enabled)
        }
    }
}

/// Recordings sent with the paperclip, as the person's own message: the files, the text typed with them.
private struct SentFilesView: View {
    let text: String?
    let files: [SentFiles.File]

    /// "30 с · Аортальная", or what is wrong with the file. A plain function: one long expression is slow for the type checker.
    static func line(_ f: SentFiles.File) -> String {
        if let problem = f.problem { return problem }
        var parts: [String] = []
        if let seconds = f.seconds { parts.append(Texts.seconds(seconds)) }
        if let point = f.point { parts.append(Texts.siteName(point)) }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        HStack {
            Spacer(minLength: 48)
            VStack(alignment: .trailing, spacing: 6) {
                ForEach(files, id: \.fileId) { f in
                    HStack(spacing: 8) {
                        Image(systemName: f.problem == nil ? "waveform" : "exclamationmark.triangle")
                            .font(.system(size: 13, weight: .semibold)).foregroundStyle(f.problem == nil ? Palette.brand : Palette.signs)
                        VStack(alignment: .leading, spacing: 0) {
                            Text(f.name).font(Typo.sans(14, .medium)).lineLimit(1).truncationMode(.middle)
                            Text(Self.line(f))
                                .font(Typo.sans(12)).foregroundStyle(f.problem == nil ? Palette.ink3 : Palette.signs)
                        }
                    }
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(Palette.paper2, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                if let text, !text.isEmpty {
                    Text(text).font(Typo.body).padding(.horizontal, 16).padding(.vertical, 10)
                        .background(Palette.paper2, in: UnevenRoundedRectangle(topLeadingRadius: 20, bottomLeadingRadius: 20, bottomTrailingRadius: 6,
                                                                               topTrailingRadius: 20, style: .continuous))
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}

private struct TypingRow: View {
    var text: String?
    @State private var on = false
    var body: some View {
        AIRow {
            HStack(spacing: 10) {
                HStack(spacing: 5) {
                    ForEach(0..<3) { i in
                        Circle().fill(Palette.ink3).frame(width: 7, height: 7)
                            .opacity(on ? 1 : 0.3)
                            .animation(.easeInOut(duration: 0.6).repeatForever().delay(Double(i) * 0.2), value: on)
                    }
                }
                if let text { Text(text).font(Typo.sans(14)).foregroundStyle(Palette.ink3) }
            }
            .padding(.vertical, 10)
            .onAppear { on = true }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(text ?? L("Помощник пишет"))
        }
    }
}

struct ChoicesView: View {
    @Environment(AppModel.self) private var app
    let choices: Choices

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if choices.multiple {
                Text(L("Можно выбрать несколько, затем «Готово»")).font(Typo.sans(12)).foregroundStyle(Palette.ink3)
            }
            FlowLayout(spacing: 8) {
                ForEach(choices.options, id: \.self) { o in
                    let on = app.chat.picked.contains(o)
                    Button { Task { await app.chat.tap(o) } } label: {
                        HStack(spacing: 6) {
                            if o == L("Добавить") { Image(systemName: "plus").font(.system(size: 13, weight: .semibold)) }
                            Text(o)
                        }
                    }
                    .buttonStyle(ChipStyle(on: on, dashed: o == L("Добавить")))
                    .sensoryFeedback(.selection, trigger: on)
                }
            }
        }
        .padding(.top, -4)
    }
}

private struct PersonNote: View {
    let person: Person
    var body: some View {
        HStack(spacing: 10) {
            Avatar(name: person.name, size: 28, relation: person.relation)
            Text(L("В семье: {0}, {1}", person.name, person.age)).font(Typo.sans(14)).foregroundStyle(Palette.ink2)
            ModelTag(person: person)
        }
        .padding(.vertical, 4)
    }
}

/// Chips that wrap onto new lines.
struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(width: proposal.width ?? .infinity, subviews)
        return CGSize(width: proposal.width ?? rows.map(\.width).max() ?? 0, height: rows.last.map { $0.y + $0.height } ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for row in arrange(width: bounds.width, subviews) {
            var x = bounds.minX
            for i in row.items {
                let s = subviews[i].sizeThatFits(.unspecified)
                subviews[i].place(at: CGPoint(x: x, y: bounds.minY + row.y), proposal: ProposedViewSize(width: min(s.width, bounds.width), height: s.height))
                x += min(s.width, bounds.width) + spacing
            }
        }
    }

    private struct Row { var items: [Int] = []; var y: CGFloat = 0; var width: CGFloat = 0; var height: CGFloat = 0 }

    private func arrange(width: CGFloat, _ subviews: Subviews) -> [Row] {
        var rows = [Row()]
        for (i, v) in subviews.enumerated() {
            let s = v.sizeThatFits(.unspecified)
            let w = min(s.width, width)
            if !rows[rows.count - 1].items.isEmpty && rows[rows.count - 1].width + spacing + w > width {
                let last = rows[rows.count - 1]
                rows.append(Row(y: last.y + last.height + spacing))
            }
            let gap = rows[rows.count - 1].items.isEmpty ? 0 : spacing
            rows[rows.count - 1].items.append(i)
            rows[rows.count - 1].width += gap + w
            rows[rows.count - 1].height = max(rows[rows.count - 1].height, s.height)
        }
        return rows
    }
}


/// Reading a picked file: inside its security scope and through a file coordinator, so a file that lives in iCloud is downloaded
/// first instead of silently giving nothing.
enum FileReading {
    /// All picked files, read in the background (never on the main thread), the way seeu reads attachments.
    static func readAll(_ urls: [URL]) async -> [(name: String, data: Data)] {
        await Task.detached(priority: .userInitiated) { urls.compactMap(read) }.value
    }

    /// One file inside its security scope and through a file coordinator, so a file in iCloud is downloaded first.
    nonisolated static func read(_ url: URL) -> (name: String, data: Data)? {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        var data: Data?
        var error: NSError?
        NSFileCoordinator().coordinate(readingItemAt: url, options: .withoutChanges, error: &error) { readable in
            data = try? Data(contentsOf: readable)
        }
        if data == nil { data = try? Data(contentsOf: url) }
        return data.map { (url.lastPathComponent, $0) }
    }
}
