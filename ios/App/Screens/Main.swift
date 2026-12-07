import AuscultKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

/// Where the signed-in person is: the chat, a page pushed over it, the menu, the "how to record" sheet.
@MainActor @Observable
final class Router {
    enum Route: Hashable { case profile, about, result(String), report(String), legal(String) }
    /// Files for the open request: one point, or several at once (each finds its point by name).
    enum Import: Equatable { case site(Site), any }
    var path: [Route] = []
    var drawer = false
    var howTo = false
    var importing: Import?                    // the file picker is open
    private(set) var lastImport: Import?      // what it was opened for: kept after the picker closes and clears `importing`

    func pick(_ target: Import) {
        lastImport = target
        importing = target
    }
}

struct MainView: View {
    @Environment(AppModel.self) private var app
    @State private var router = Router()
    @Namespace private var zoom

    var body: some View {
        @Bindable var router = router
        NavigationStack(path: $router.path) {
            ChatScreen()
                .toolbar(.hidden, for: .navigationBar)
                .navigationDestination(for: Router.Route.self) { route in
                    switch route {
                    case .profile: ProfileView()
                    case .about: AboutView()
                    case .result(let id): ResultView(id: id).zoomFrom("card-\(id)", in: zoom)
                    case .report(let id): ReportView(id: id)
                    case .legal(let id): LegalView(document: Legal.all.first { $0.id == id } ?? Legal.terms)
                    }
                }
        }
        .environment(\.zoomNamespace, zoom)
        .overlay { DrawerView().allowsHitTesting(router.drawer) }
        .sheet(isPresented: $router.howTo) { HowToSheet().presentationDetents([.large]).presentationDragIndicator(.visible) }
        .environment(router)
        .task { await demoRoute() }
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

    var body: some View {
        let chat = app.chat
        VStack(spacing: 0) {
            TopBar(menu: { typing = false; withAnimation(.spring(duration: 0.35)) { router.drawer = true } },
                   new: { Task { await chat.startNew() } })
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        ForEach(chat.messages) { m in
                            MessageView(message: m).id(m.id)
                        }
                        switch chat.busy {
                        case .sending: TypingRow().id("busy")
                        case .explaining: TypingRow(text: "Сопоставляю результат с вашими ответами и составляю план…").id("busy")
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
        .fileImporter(isPresented: Binding(get: { router.importing != nil }, set: { if !$0 { router.importing = nil } }),
                      allowedContentTypes: [.wav, UTType(filenameExtension: "flac") ?? .audio, .audio],
                      allowsMultipleSelection: router.importing == .any) { result in
            let target = router.lastImport
            router.importing = nil
            guard case .success(let urls) = result else { return }
            let files = urls.compactMap { url -> (name: String, data: Data)? in
                let scoped = url.startAccessingSecurityScopedResource()
                defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                return (try? Data(contentsOf: url)).map { (url.lastPathComponent, $0) }
            }
            if case .site(let site) = target, let f = files.first {
                chat.attach(site, fileName: f.name, data: f.data)
            } else {
                chat.attach(files: files)
            }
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
    let menu: () -> Void
    let new: () -> Void
    var body: some View {
        HStack {
            IconButton(symbol: "line.3.horizontal", label: "Меню", action: menu)
            Spacer()
            VStack(spacing: 0) {
                Text("Auscult").font(Typo.serifItalic(20)).foregroundStyle(Palette.ink)
                Text("ИИ-проверка сердца").font(Typo.sans(11, relativeTo: .caption2)).tracking(0.3).foregroundStyle(Palette.ink3)
            }
            Spacer()
            IconButton(symbol: "square.and.pencil", label: "Новая проверка", action: new)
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
                    if n.retry { Button("Повторить") { Task { await chat.retry() } }.font(Typo.sans(14, .semibold)) }
                    if n.howTo { Button("Как записать") { router.howTo = true }.font(Typo.sans(14, .semibold)) }
                    Button { chat.notice = nil } label: { Image(systemName: "xmark").font(.system(size: 13, weight: .semibold)).frame(width: 32, height: 32) }
                        .accessibilityLabel("Закрыть")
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
                    Button { Task { await chat.confirmPicked() } } label: { Label("Готово, дальше", systemImage: "chevron.right").labelStyle(TrailingIcon()) }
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
            HStack(spacing: 4) {
                if chat.activeRequest != nil {
                    IconButton(symbol: "paperclip", label: "Прикрепить записи", action: { typing.wrappedValue = false; router.pick(.any) })
                } else {
                    IconButton(symbol: "questionmark.circle", label: "Как записать сердце", action: { router.howTo = true })
                }
                TextField(chat.activeRequest != nil ? "Вопрос о записи" : "Сообщение", text: $chat.draft, axis: .vertical)
                    .font(Typo.sans(16)).lineLimit(1...5).focused(typing)
                    .padding(.vertical, 10)
                Button { Task { await chat.sendDraft() } } label: {
                    Image(systemName: "arrow.up").font(.system(size: 17, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 40, height: 40).background(chat.canSend ? Palette.brand : Palette.ink4, in: Circle())
                }
                .disabled(!chat.canSend).accessibilityLabel("Отправить")
            }
            .padding(6)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).strokeBorder(Palette.line))
            .shadow(color: Color(red: 0.31, green: 0.16, blue: 0.12).opacity(0.07), radius: 12, y: 6)
            .padding(.horizontal, 12).padding(.bottom, 8)
        }
        .animation(.easeOut(duration: 0.2), value: chat.notice)
    }

    private func suggestion(_ s: String) async {
        if s == "Насколько это точно?" { router.path.append(.about); return }
        await app.chat.send(s)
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
            Mine(text: m.text ?? "Записи отправлены", icon: "paperclip")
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
            .accessibilityLabel(text ?? "Помощник пишет")
        }
    }
}

struct ChoicesView: View {
    @Environment(AppModel.self) private var app
    let choices: Choices

    var body: some View {
        FlowLayout(spacing: 8) {
            ForEach(choices.options, id: \.self) { o in
                let on = app.chat.picked.contains(o)
                Button { Task { await app.chat.tap(o) } } label: {
                    HStack(spacing: 6) {
                        if o == "Добавить" { Image(systemName: "plus").font(.system(size: 13, weight: .semibold)) }
                        Text(o)
                    }
                }
                .buttonStyle(ChipStyle(on: on, dashed: o == "Добавить"))
                .sensoryFeedback(.selection, trigger: on)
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
            Text("В семье: \(person.name), \(person.age)").font(Typo.sans(14)).foregroundStyle(Palette.ink2)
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
